"""Plan and summarize the YOLO class-imbalance ablation and cross-dataset tests.

``plan`` prints the training, evaluation, and export commands with fixed run
names. ``summarize`` reads the ``metrics.json`` reports written by
``evaluation.cli`` and writes Markdown/CSV tables and the normalized confusion
matrices to ``emotion_recognition/YOLO_train/results/``.

Example:
    python -m emotion_recognition.YOLO_train.experiments plan --device 0
    python -m emotion_recognition.YOLO_train.experiments summarize
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

from emotion_recognition.YOLO_train.labels import CLASS_NAMES
from emotion_recognition.YOLO_train.train import REPO_ROOT

CONFIG_DIR = "emotion_recognition/YOLO_train/configs"
RESULTS_DIR = REPO_ROOT / "emotion_recognition" / "YOLO_train" / "results"
EVAL_ROOT = "runs/evaluation/yolo"

ABLATIONS = ("ce", "weighted_ce", "sampler", "focal", "focal_weighted")
ABLATION_DATASET = "emotion_domestic"

# Training config and the split used for testing. AffectNet and Emotion-Domestic
# have no separate test split, so their validation split is used.
DATASETS = {
    "affectnet": {"display": "AffectNet", "config": "affectnet.yaml", "eval": "daaset/AffectNet/val"},
    "rafdb": {"display": "RAF-DB", "config": "rafdb.yaml", "eval": "daaset/RAF-DB/test"},
    "emotion_domestic": {
        "display": "Emotion-Domestic",
        "config": "emotion_domestic.yaml",
        "eval": "daaset/Emotion-Domestic/val",
    },
}
BASELINE_RUN = "baseline"
# The ``ce`` ablation run uses exactly the Emotion-Domestic baseline settings, so
# its weights are reused for the cross-dataset test instead of training twice.
REUSED_BASELINES = {"emotion_domestic": "ce"}


def ablation_weights(name):
    return f"runs/yolo/ablation/{name}/weights/best.pt"


def baseline_weights(dataset):
    if dataset in REUSED_BASELINES:
        return ablation_weights(REUSED_BASELINES[dataset])
    return f"runs/yolo/{dataset}/{BASELINE_RUN}/weights/best.pt"


def ablation_report_dir(name):
    return f"{EVAL_ROOT}/ablation/{name}"


def cross_report_dir(train_set, test_set):
    return f"{EVAL_ROOT}/cross/{train_set}__{test_set}"


def _eval_command(weights, data, dataset_name, model_name, output, device):
    return (
        f"python -m evaluation.cli --backend yolo --weights {weights} --data {data} "
        f"--dataset-name {dataset_name} --model-name {model_name} --output {output} --device {device}"
    )


def plan_commands(device="0"):
    """Return the ordered shell commands for every experiment."""
    train = "python -m emotion_recognition.YOLO_train.train"
    commands = ["# Class-imbalance ablation on Emotion-Domestic"]
    ablation_data = DATASETS[ABLATION_DATASET]["eval"]
    for name in ABLATIONS:
        commands.append(f"{train} --config {CONFIG_DIR}/ablation/{name}.yaml --device {device}")
        commands.append(
            _eval_command(ablation_weights(name), ablation_data, "Emotion-Domestic", f"yolo-{name}",
                          ablation_report_dir(name), device)
        )

    commands.append("# Cross-dataset tests: train on each dataset, test on all three")
    for dataset, info in DATASETS.items():
        if dataset in REUSED_BASELINES:
            continue
        commands.append(
            f"{train} --config {CONFIG_DIR}/{info['config']} --name {BASELINE_RUN} --device {device}"
        )
    for train_set in DATASETS:
        for test_set, info in DATASETS.items():
            commands.append(
                _eval_command(baseline_weights(train_set), info["eval"], info["display"],
                              f"yolo-{train_set}", cross_report_dir(train_set, test_set), device)
            )

    commands.append("# ONNX export of the baseline models")
    for dataset in DATASETS:
        commands.append(f"python -m emotion_recognition.YOLO_train.export --weights {baseline_weights(dataset)}")
    return commands


def load_metrics(report_dir):
    """Return the parsed ``metrics.json`` in ``report_dir``, or ``None`` if missing."""
    path = Path(report_dir) / "metrics.json"
    if not path.is_file():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if list(metrics.get("class_order", [])) != list(CLASS_NAMES):
        raise ValueError(f"Unexpected class order in {path}: {metrics.get('class_order')}")
    return metrics


def _fmt(value):
    return "-" if value is None else f"{value:.4f}"


def ablation_rows(root):
    rows = []
    for name in ABLATIONS:
        metrics = load_metrics(Path(root) / ablation_report_dir(name))
        row = {"config": name}
        row["accuracy"] = metrics["accuracy"] if metrics else None
        row["macro_recall"] = metrics["macro_recall"] if metrics else None
        row["macro_f1"] = metrics["macro_f1"] if metrics else None
        for label in CLASS_NAMES:
            row[f"recall_{label}"] = metrics["per_class"][label]["recall"] if metrics else None
        rows.append(row)
    return rows


def cross_matrix(root, metric="macro_f1"):
    """Return ``{train_set: {test_set: value}}`` for one metric."""
    matrix = {}
    for train_set in DATASETS:
        matrix[train_set] = {}
        for test_set in DATASETS:
            metrics = load_metrics(Path(root) / cross_report_dir(train_set, test_set))
            matrix[train_set][test_set] = metrics[metric] if metrics else None
    return matrix


def ablation_markdown(rows):
    header = ["Config", "Accuracy", "Macro Recall", "Macro F1", *[f"{label} recall" for label in CLASS_NAMES]]
    keys = ["accuracy", "macro_recall", "macro_f1", *[f"recall_{label}" for label in CLASS_NAMES]]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" + " ---: |" * (len(header) - 1)]
    for row in rows:
        lines.append("| " + " | ".join([f"`{row['config']}`", *[_fmt(row[key]) for key in keys]]) + " |")
    return "\n".join(lines)


def cross_markdown(matrix):
    names = [DATASETS[key]["display"] for key in DATASETS]
    lines = ["| Train \\ Test | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]
    for train_set, row in matrix.items():
        cells = [_fmt(row[test_set]) for test_set in DATASETS]
        lines.append(f"| {DATASETS[train_set]['display']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(root=REPO_ROOT, output_dir=RESULTS_DIR):
    """Write result tables and figures; return the report directories that were missing."""
    root, output_dir = Path(root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    missing = []

    rows = ablation_rows(root)
    keys = list(rows[0])
    _write_csv(output_dir / "ablation.csv", keys, [[row[key] for key in keys] for row in rows])

    f1 = cross_matrix(root, "macro_f1")
    accuracy = cross_matrix(root, "accuracy")
    for name, matrix in (("cross_dataset_macro_f1.csv", f1), ("cross_dataset_accuracy.csv", accuracy)):
        _write_csv(output_dir / name, ["train", *DATASETS],
                   [[train_set, *[matrix[train_set][t] for t in DATASETS]] for train_set in DATASETS])

    report_dirs = [(f"ablation_{name}", ablation_report_dir(name)) for name in ABLATIONS]
    report_dirs += [
        (f"cross_{train_set}__{test_set}", cross_report_dir(train_set, test_set))
        for train_set in DATASETS for test_set in DATASETS
    ]
    for figure_name, report_dir in report_dirs:
        source = root / report_dir / "confusion_matrix_normalized.png"
        if not (root / report_dir / "metrics.json").is_file():
            missing.append(report_dir)
        elif source.is_file():
            figures.mkdir(exist_ok=True)
            shutil.copyfile(source, figures / f"{figure_name}.png")

    ablation_data = DATASETS[ABLATION_DATASET]
    text = [
        "# YOLO Experiment Results",
        "",
        "Generated by `python -m emotion_recognition.YOLO_train.experiments summarize` from the",
        "`evaluation.cli` reports. `-` marks experiments that have not been run.",
        "",
        "## Class-imbalance ablation",
        "",
        f"Trained on {ablation_data['display']} train, evaluated on `{ablation_data['eval']}`.",
        "",
        ablation_markdown(rows),
        "",
        "## Cross-dataset Macro F1",
        "",
        "Rows are training sets, columns are test splits: "
        + ", ".join(f"`{info['eval']}`" for info in DATASETS.values()) + ".",
        "",
        cross_markdown(f1),
        "",
        "## Cross-dataset Accuracy",
        "",
        cross_markdown(accuracy),
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(text), encoding="utf-8")
    return missing


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="YOLO ablation and cross-dataset experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Print the experiment commands")
    plan.add_argument("--device", default="0")
    summary = sub.add_parser("summarize", help="Write result tables from evaluation reports")
    summary.add_argument("--root", default=str(REPO_ROOT), help="Directory containing runs/")
    summary.add_argument("--output", default=str(RESULTS_DIR))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "plan":
        print("\n".join(plan_commands(args.device)))
        return None
    missing = summarize(args.root, args.output)
    print(f"Results written to: {args.output}")
    if missing:
        print(f"{len(missing)} report(s) not found:")
        for report_dir in missing:
            print(f"  {report_dir}")
    return missing


if __name__ == "__main__":
    main()
