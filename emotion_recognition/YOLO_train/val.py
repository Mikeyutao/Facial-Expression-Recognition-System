"""Evaluate a trained YOLO11 classification model with Top-1 / Top-5 accuracy.

Example:
    python -m emotion_recognition.YOLO_train.val --weights runs/yolo/rafdb/<run>/weights/best.pt --data daaset/RAF-DB --split val test
"""

import argparse
from pathlib import Path

from emotion_recognition.YOLO_train.train import REPO_ROOT, resolve_path

SPLITS = ("train", "val", "test")
DEFAULT_PROJECT = REPO_ROOT / "runs" / "yolo" / "val"


def check_split(data_dir, split):
    """Return the split directory, or raise with the folders that do exist."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")

    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    split_dir = data_dir / split
    if not split_dir.is_dir():
        found = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
        raise FileNotFoundError(
            f"Split {split!r} not found in {data_dir} (found: {found}). "
            "Ultralytics expects split folders named train, val, and test."
        )
    return split_dir


def evaluate(model, data_dir, split, batch=128, imgsz=224, device=None, project=None):
    """Run validation on one split and return Top-1 / Top-5 accuracy."""
    check_split(data_dir, split)
    metrics = model.val(
        data=str(data_dir),
        split=split,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=str(project or DEFAULT_PROJECT),
        name=split,
    )
    return {"top1": float(metrics.top1), "top5": float(metrics.top5)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a YOLO11 expression classifier")
    parser.add_argument("--weights", required=True, help="Trained checkpoint (best.pt)")
    parser.add_argument("--data", required=True, help="Dataset root (relative to the repository root)")
    parser.add_argument("--split", nargs="+", default=["val"], choices=SPLITS)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--device", help="Device, e.g. 0, 0,1, or cpu")
    parser.add_argument("--project", help="Output directory for validation results")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data_dir = resolve_path(args.data)
    for split in args.split:
        check_split(data_dir, split)

    from ultralytics import YOLO

    model = YOLO(str(resolve_path(args.weights)))
    project = resolve_path(args.project) if args.project else None
    results = {}
    for split in args.split:
        results[split] = evaluate(model, data_dir, split, args.batch, args.imgsz, args.device, project)
        print(f"{split} - Top-1 Accuracy: {results[split]['top1']:.4f}")
        print(f"{split} - Top-5 Accuracy: {results[split]['top5']:.4f}")
    return results


if __name__ == "__main__":
    main()
