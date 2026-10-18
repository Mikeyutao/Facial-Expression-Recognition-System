"""Prediction adapters that expose one common ``(N, 7)`` interface."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

from emotion_recognition.YOLO_train.infer import load_model as load_yolo_model
from emotion_recognition.YOLO_train.infer import predict_probs as predict_yolo_probs
from emotion_recognition.YOLO_train.labels import NUM_CLASSES


def resolve_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class YoloPredictor:
    def __init__(self, weights: str | Path, image_size: int = 224, device: str | None = None):
        self.model = load_yolo_model(weights)
        self.image_size = image_size
        self.device = None if device in (None, "auto") else device

    def __call__(self, image_paths: Sequence[str]) -> np.ndarray:
        return predict_yolo_probs(self.model, list(image_paths), self.image_size, self.device)


def _checkpoint_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("CNN checkpoint must contain a state dictionary")
    for key in ("model_state_dict", "ema_state_dict", "state_dict_ema", "state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            checkpoint = value
            break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError("CNN checkpoint does not contain model weights")

    cleaned: dict[str, torch.Tensor] = {}
    has_dann_backbone = any(
        str(key).removeprefix("module.").startswith("backbone.") for key in checkpoint
    )
    for raw_key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = str(raw_key)
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        if has_dann_backbone:
            if not key.startswith("backbone."):
                continue
            key = key[len("backbone.") :]
        cleaned[key] = value
    if not cleaned:
        raise ValueError("CNN checkpoint contains no tensor weights")
    return cleaned


class CnnPredictor:
    def __init__(
        self,
        weights: str | Path,
        architecture: str,
        image_size: int = 224,
        device: str | None = None,
        drop_rate: float = 0.0,
    ):
        import timm

        self.device = resolve_device(device)
        self.image_size = image_size
        self.model = timm.create_model(
            architecture,
            pretrained=False,
            num_classes=NUM_CLASSES,
            drop_rate=drop_rate,
        )
        checkpoint = torch.load(Path(weights).expanduser(), map_location="cpu")
        state_dict = _checkpoint_state_dict(checkpoint)
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"Checkpoint does not match architecture {architecture!r}: {exc}"
            ) from exc
        self.model.to(self.device).eval()
        self.mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        self.std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

    def _read_image(self, image_path: str) -> torch.Tensor:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read evaluation image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        return torch.from_numpy(np.transpose(image, (2, 0, 1)))

    def __call__(self, image_paths: Sequence[str]) -> np.ndarray:
        batch = torch.stack([self._read_image(path) for path in image_paths]).to(self.device)
        with torch.inference_mode():
            output = self.model(batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            probabilities = torch.softmax(output, dim=1)
        return probabilities.detach().cpu().numpy()
