"""Train a YOLO11 classification model from a dataset configuration file.

Example:
    python -m emotion_recognition.YOLO_train.train --config emotion_recognition/YOLO_train/configs/rafdb.yaml --device 0

A configuration may set ``base`` to another configuration file (relative to
itself) and override its keys. An optional ``imbalance`` block selects weighted
sampling and the training loss (see ``trainer.py``).
"""

import argparse
import time
from pathlib import Path

import yaml

from emotion_recognition.YOLO_train.losses import LOSS_TYPES

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_KEYS = ("data", "project")
# Command-line options that override the configuration file when given.
OVERRIDE_KEYS = ("model", "data", "project", "name", "epochs", "batch", "imgsz", "device", "workers", "patience")
IMBALANCE_OVERRIDE_KEYS = ("loss", "sampler", "focal_gamma")


def resolve_path(path):
    """Resolve a relative path against the repository root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def read_config(config_path):
    """Read a YAML configuration, merging it over its ``base`` file if set."""
    config_path = Path(config_path)
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")

    base = cfg.pop("base", None)
    if base is None:
        return cfg
    merged = read_config(config_path.parent / base)
    merged.update(cfg)
    return merged


def load_config(config_path, overrides=None, imbalance_overrides=None):
    """Load a configuration and apply non-empty overrides."""
    cfg = read_config(config_path)

    for key, value in (overrides or {}).items():
        if value is not None:
            cfg[key] = value

    imbalance = {key: value for key, value in (imbalance_overrides or {}).items() if value is not None}
    if imbalance:
        cfg["imbalance"] = {**(cfg.get("imbalance") or {}), **imbalance}

    for key in ("model", "data"):
        if key not in cfg:
            raise ValueError(f"Configuration is missing required key {key!r}: {config_path}")
    return cfg


def build_train_args(cfg):
    """Split a configuration into the model name and Ultralytics train arguments."""
    args = dict(cfg)
    model_name = args.pop("model")
    args.pop("imbalance", None)
    for key in PATH_KEYS:
        if key in args:
            args[key] = str(resolve_path(args[key]))
    args.setdefault("name", f"train_{time.strftime('%Y-%m-%d_%H-%M-%S')}")
    return model_name, args


def build_trainer(cfg):
    """Return the custom trainer class for an ``imbalance`` block, or ``None``."""
    if not cfg.get("imbalance"):
        return None
    device = str(cfg.get("device") or "")
    if "," in device or device.startswith("["):
        raise ValueError("Class-imbalance training supports a single device only")

    from emotion_recognition.YOLO_train.trainer import make_trainer

    return make_trainer(cfg["imbalance"])


def train(cfg):
    """Train a model and return its validation metrics."""
    from ultralytics import YOLO

    model_name, train_args = build_train_args(cfg)
    if not Path(train_args["data"]).is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {train_args['data']}")

    trainer = build_trainer(cfg)
    model = YOLO(model_name)
    model.train(trainer=trainer, **train_args)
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
    parser.add_argument("--loss", choices=LOSS_TYPES, help="Training loss for class-imbalance experiments")
    parser.add_argument("--sampler", action=argparse.BooleanOptionalAction, default=None,
                        help="Use inverse-frequency weighted sampling")
    parser.add_argument("--focal-gamma", dest="focal_gamma", type=float)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    overrides = {key: getattr(args, key) for key in OVERRIDE_KEYS}
    imbalance_overrides = {key: getattr(args, key) for key in IMBALANCE_OVERRIDE_KEYS}
    train(load_config(args.config, overrides, imbalance_overrides))


if __name__ == "__main__":
    main()
