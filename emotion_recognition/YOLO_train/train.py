"""Train a YOLO11 classification model from a dataset configuration file.

Example:
    python -m emotion_recognition.YOLO_train.train --config emotion_recognition/YOLO_train/configs/rafdb.yaml --device 0
"""

import argparse
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_KEYS = ("data", "project")
# Command-line options that override the configuration file when given.
OVERRIDE_KEYS = ("model", "data", "project", "name", "epochs", "batch", "imgsz", "device", "workers", "patience")


def resolve_path(path):
    """Resolve a relative path against the repository root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(config_path, overrides=None):
    """Load a YAML configuration and apply non-empty overrides."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")

    for key, value in (overrides or {}).items():
        if value is not None:
            cfg[key] = value

    for key in ("model", "data"):
        if key not in cfg:
            raise ValueError(f"Configuration is missing required key {key!r}: {config_path}")
    return cfg


def build_train_args(cfg):
    """Split a configuration into the model name and Ultralytics train arguments."""
    args = dict(cfg)
    model_name = args.pop("model")
    for key in PATH_KEYS:
        if key in args:
            args[key] = str(resolve_path(args[key]))
    args.setdefault("name", f"train_{time.strftime('%Y-%m-%d_%H-%M-%S')}")
    return model_name, args


def train(cfg):
    """Train a model and return its validation metrics."""
    from ultralytics import YOLO

    model_name, train_args = build_train_args(cfg)
    if not Path(train_args["data"]).is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {train_args['data']}")

    model = YOLO(model_name)
    model.train(**train_args)
    # After training the model holds the best checkpoint.
    metrics = model.val(
        data=train_args["data"],
        split="val",
        device=train_args.get("device"),
        project=train_args.get("project", str(REPO_ROOT / "runs" / "yolo")),
        name=f"{train_args['name']}_val",
    )
    print(f"Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"Top-5 Accuracy: {metrics.top5:.4f}")
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a YOLO11 expression classifier")
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--model", help="Pretrained model or checkpoint, e.g. yolo11s-cls.pt")
    parser.add_argument("--data", help="Dataset root with train/ and val/ (relative to the repository root)")
    parser.add_argument("--project", help="Output directory for training runs")
    parser.add_argument("--name", help="Run name; defaults to a timestamp")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", help="Device, e.g. 0, 0,1, or cpu")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    overrides = {key: getattr(args, key) for key in OVERRIDE_KEYS}
    train(load_config(args.config, overrides))


if __name__ == "__main__":
    main()
