"""Compare and rank deployable expression classifiers.

The input is a JSON manifest whose candidates point at reports produced by
``evaluation.cli``.  Accuracy is never inferred from filenames or checkpoints:
only real ``metrics.json`` files are accepted.  Optional latency benchmarking
uses the same predictor adapters as the unified backend runner.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np

from emotion_recognition.YOLO_train.labels import CLASS_NAMES
from evaluation.predictors import CnnPredictor, OnnxPredictor, YoloPredictor


@dataclass(frozen=True)
class CandidateSummary:
    name: str
    backend: str
    weights: str
    datasets: list[str]
    mean_accuracy: float
    mean_macro_f1: float
    worst_macro_f1: float
    model_size_mb: float
    latency_ms: float | None
    fps: float | None
    dataset_metrics: dict[str, dict[str, float]]


def _finite_metric(value: Any, name: str, path: Path) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} in {path} must be numeric") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} in {path} must be between 0 and 1")
    return number


def load_metrics(path: str | Path) -> dict[str, Any]:
    metrics_path = Path(path).expanduser().resolve()
    if metrics_path.is_dir():
        metrics_path = metrics_path / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {metrics_path}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if payload.get("class_order") != list(CLASS_NAMES):
        raise ValueError(f"Unexpected class order in {metrics_path}")
    _finite_metric(payload.get("accuracy"), "accuracy", metrics_path)
    _finite_metric(payload.get("macro_f1"), "macro_f1", metrics_path)
    return payload


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def model_artifact_size_bytes(weights: str | Path) -> int:
    """Return deployable model size, including ONNX external tensor files."""
    model_path = Path(weights).expanduser().resolve()
    total = model_path.stat().st_size
    if model_path.suffix.lower() != ".onnx":
        return total

    try:
        import onnx

        model = onnx.load(str(model_path), load_external_data=False)
    except Exception:
        # Keep comparison compatible with minimal/fake ONNX fixtures. Real
        # candidates are validated by the predictor before benchmarking.
        return total

    parent = model_path.parent.resolve()
    external_paths: set[Path] = set()
    for tensor in model.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        metadata = {item.key: item.value for item in tensor.external_data}
        location = metadata.get("location")
        if not location:
            raise ValueError(f"ONNX external tensor has no location: {model_path}")
        external = (parent / location).resolve()
        try:
            external.relative_to(parent)
        except ValueError as exc:
            raise ValueError(
                f"ONNX external tensor escapes the model directory: {location}"
            ) from exc
        if not external.is_file():
            raise FileNotFoundError(
                f"ONNX external tensor file not found for {model_path}: {external}"
            )
        external_paths.add(external)
    return total + sum(path.stat().st_size for path in external_paths)


def _build_predictor(candidate: dict[str, Any], weights: Path):
    backend = str(candidate.get("backend", "")).lower()
    image_size = int(candidate.get("image_size", 224))
    device = candidate.get("device", "auto")
    if backend == "yolo":
        return YoloPredictor(weights, image_size, device)
    if backend == "cnn":
        architecture = candidate.get("architecture")
        if not architecture:
            raise ValueError(f"Candidate {candidate.get('name')!r} requires architecture")
        return CnnPredictor(
            weights,
            str(architecture),
            image_size,
            device,
            float(candidate.get("drop_rate", 0.0)),
        )
    if backend == "onnx":
        return OnnxPredictor(weights, image_size, device)
    raise ValueError(f"Unsupported backend for {candidate.get('name')!r}: {backend!r}")


def _synchronize_accelerator() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "synchronize"):
            mps.synchronize()
    except (ImportError, RuntimeError):
        pass


def benchmark_predictor(
    predictor: Any,
    *,
    image_size: int = 224,
    warmup_runs: int = 3,
    measured_runs: int = 20,
) -> tuple[float, float]:
    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be non-negative and measured_runs positive")
    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for _ in range(warmup_runs):
        predictor([image])
    _synchronize_accelerator()
    timings = []
    for _ in range(measured_runs):
        started = time.perf_counter()
        predictor([image])
        _synchronize_accelerator()
        timings.append((time.perf_counter() - started) * 1000.0)
    latency_ms = float(statistics.median(timings))
    return latency_ms, 1000.0 / latency_ms if latency_ms > 0 else math.inf


def summarize_candidate(
    candidate: dict[str, Any],
    base: Path,
    *,
    benchmark: bool,
    warmup_runs: int,
    measured_runs: int,
) -> CandidateSummary:
    name = str(candidate.get("name", "")).strip()
    backend = str(candidate.get("backend", "")).lower()
    if not name or not backend:
        raise ValueError("Every candidate requires non-empty name and backend")
    weights = _resolve(base, candidate.get("weights", ""))
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found for {name}: {weights}")
    reports = candidate.get("reports")
    if not isinstance(reports, dict) or not reports:
        raise ValueError(f"Candidate {name!r} requires at least one named report")

    accuracy = []
    macro_f1 = []
    dataset_metrics: dict[str, dict[str, float]] = {}
    for dataset, report_path in reports.items():
        payload = load_metrics(_resolve(base, report_path))
        dataset_accuracy = _finite_metric(payload["accuracy"], "accuracy", Path(report_path))
        dataset_macro_f1 = _finite_metric(payload["macro_f1"], "macro_f1", Path(report_path))
        accuracy.append(dataset_accuracy)
        macro_f1.append(dataset_macro_f1)
        dataset_metrics[str(dataset)] = {
            "accuracy": dataset_accuracy,
            "macro_f1": dataset_macro_f1,
        }

    latency_ms = fps = None
    if benchmark:
        predictor = _build_predictor(candidate, weights)
        latency_ms, fps = benchmark_predictor(
            predictor,
            image_size=int(candidate.get("image_size", 224)),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
    return CandidateSummary(
        name=name,
        backend=backend,
        weights=str(candidate.get("weights")),
        datasets=[str(value) for value in reports],
        mean_accuracy=float(statistics.fmean(accuracy)),
        mean_macro_f1=float(statistics.fmean(macro_f1)),
        worst_macro_f1=float(min(macro_f1)),
        model_size_mb=model_artifact_size_bytes(weights) / (1024.0 * 1024.0),
        latency_ms=latency_ms,
        fps=fps,
        dataset_metrics=dataset_metrics,
    )


def top_ranked_candidate(summaries: list[CandidateSummary]) -> CandidateSummary:
    if not summaries:
        raise ValueError("No complete model candidates were supplied")
    expected = set(summaries[0].datasets)
    for summary in summaries[1:]:
        if set(summary.datasets) != expected:
            raise ValueError("All candidates must use the same named evaluation datasets")
    return min(
        summaries,
        key=lambda item: (
            -item.mean_macro_f1,
            -item.worst_macro_f1,
            -item.mean_accuracy,
            item.latency_ms if item.latency_ms is not None else math.inf,
            item.model_size_mb,
            item.name,
        ),
    )


def _fmt(value: float | None, digits: int = 4) -> str:
    return "not measured" if value is None else f"{value:.{digits}f}"


def write_comparison_report(
    summaries: list[CandidateSummary],
    top_ranked: CandidateSummary,
    output_dir: str | Path,
    *,
    report_title: str = "Multi-model comparison",
    status: str = "benchmark",
    notes: list[str] | None = None,
) -> Path:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(summaries[0]))
    with (output / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for item in summaries:
            writer.writerow(asdict(item))

    with (output / "cross_dataset_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("model", "dataset", "accuracy", "macro_f1"),
            lineterminator="\n",
        )
        writer.writeheader()
        for item in summaries:
            for dataset, metrics in item.dataset_metrics.items():
                writer.writerow({"model": item.name, "dataset": dataset, **metrics})

    payload = {
        "status": status,
        "notes": notes or [],
        "comparison_policy": [
            "highest mean cross-dataset Macro F1",
            "highest worst-dataset Macro F1",
            "highest mean Accuracy",
            "lowest median single-image latency",
            "smallest model size",
        ],
        "benchmark_metric_leader": asdict(top_ranked),
        "candidates": [asdict(item) for item in summaries],
    }
    (output / "comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    lines = [
        f"# {report_title}",
        "",
        "All accuracy values come from `evaluation.cli` reports. Latency is the median",
        "single-face inference time on the machine that generated this report.",
        "",
    ]
    if notes:
        lines.extend(["> Status: **" + status + "**. " + " ".join(notes), ""])
    lines.extend(
        [
            "## Aggregate comparison",
            "",
            "| Model | Backend | Mean Accuracy | Mean Macro F1 | Worst Macro F1 | Size (MB) | Latency (ms) | FPS |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in summaries:
        lines.append(
            f"| {item.name} | {item.backend} | {item.mean_accuracy:.4f} | "
            f"{item.mean_macro_f1:.4f} | {item.worst_macro_f1:.4f} | "
            f"{item.model_size_mb:.2f} | {_fmt(item.latency_ms, 2)} | {_fmt(item.fps, 2)} |"
        )
    lines.extend(["", "## Cross-dataset results", ""])
    dataset_names = summaries[0].datasets
    lines.append(
        "| Model | "
        + " | ".join(f"{dataset} Accuracy / Macro F1" for dataset in dataset_names)
        + " |"
    )
    lines.append("| --- | " + " | ".join("---:" for _ in dataset_names) + " |")
    for item in summaries:
        lines.append(
            f"| {item.name} | "
            + " | ".join(
                f"{item.dataset_metrics[dataset]['accuracy']:.4f} / "
                f"{item.dataset_metrics[dataset]['macro_f1']:.4f}"
                for dataset in dataset_names
            )
            + " |"
        )

    lines.extend(
        [
            "",
            f"## Benchmark metric leader: {top_ranked.name}",
            "",
            f"`{top_ranked.name}` ranks first by mean cross-dataset Macro F1 "
            f"({top_ranked.mean_macro_f1:.4f}). The deterministic tie-break order is "
            "worst-dataset Macro F1, mean Accuracy, latency, model size, then name.",
            "This is a descriptive benchmark result, not selection of a final deployment model. "
            "All compared models remain available through the common backend.",
            "",
        ]
    )
    (output / "README.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    return output


def run_comparison(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    benchmark: bool = True,
    warmup_runs: int = 3,
    measured_runs: int = 20,
) -> tuple[list[CandidateSummary], CandidateSummary, Path]:
    manifest = Path(manifest_path).expanduser().resolve()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Manifest must contain a non-empty candidates list")
    base = _resolve(manifest.parent, payload.get("root", "."))
    summaries = [
        summarize_candidate(
            candidate,
            base,
            benchmark=benchmark,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
        for candidate in candidates
    ]
    top_ranked = top_ranked_candidate(summaries)
    report_title = str(payload.get("report_title", "Multi-model comparison")).strip()
    status = str(payload.get("status", "final")).strip().lower()
    notes = payload.get("notes", [])
    if status not in {"benchmark", "final"}:
        raise ValueError("Manifest status must be 'benchmark' or 'final'")
    if not report_title:
        raise ValueError("Manifest report_title must be non-empty")
    if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
        raise ValueError("Manifest notes must be a list of strings")
    output = write_comparison_report(
        summaries,
        top_ranked,
        output_dir,
        report_title=report_title,
        status=status,
        notes=notes,
    )
    return summaries, top_ranked, output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare and rank deployable expression models")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="runs/model-comparison")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--measured-runs", type=int, default=20)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    _, top_ranked, output = run_comparison(
        args.manifest,
        args.output,
        benchmark=not args.skip_benchmark,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
    )
    print(f"Benchmark metric leader: {top_ranked.name}")
    print(f"Report: {output}")
    return top_ranked


if __name__ == "__main__":
    main()
