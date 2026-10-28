"""Prediction adapters that expose one common ``(N, 7)`` interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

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


ImageInput = str | Path | np.ndarray


class YoloPredictor:
    def __init__(self, weights: str | Path, image_size: int = 224, device: str | None = None):
        self.model = load_yolo_model(weights)
        self.image_size = image_size
        self.device = None if device in (None, "auto") else device

    def __call__(self, images: Sequence[ImageInput]) -> np.ndarray:
        return predict_yolo_probs(self.model, list(images), self.image_size, self.device)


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

    def _read_image(self, image: ImageInput) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or 0 in image.shape[:2]:
                raise ValueError("CNN image arrays must be non-empty uint8 BGR images")
            image = image.copy()
            source = "image array"
        else:
            source = str(image)
            image = cv2.imread(source)
        if image is None:
            raise ValueError(f"Cannot read image: {source}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        return torch.from_numpy(np.transpose(image, (2, 0, 1)))

    def __call__(self, images: Sequence[ImageInput]) -> np.ndarray:
        batch = torch.stack([self._read_image(image) for image in images]).to(self.device)
        with torch.inference_mode():
            output = self.model(batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            probabilities = torch.softmax(output, dim=1)
        return probabilities.detach().cpu().numpy()


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


class OnnxPredictor:
    """Run a seven-class ONNX classifier on aligned BGR face images.

    ONNX outputs must already follow the project class order. Both logits and
    probability outputs are accepted. ``session_factory`` is injectable so the
    runtime contract can be tested without a platform-specific ONNX wheel.
    """

    def __init__(
        self,
        weights: str | Path,
        image_size: int = 224,
        device: str | None = None,
        session_factory: Callable[..., Any] | None = None,
    ):
        weights_path = Path(weights).expanduser()
        if not weights_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {weights_path}")
        requested = (device or "auto").lower()
        if session_factory is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    "onnxruntime is required for --expression-backend onnx"
                ) from exc
            preload_dlls = getattr(ort, "preload_dlls", None)
            if callable(preload_dlls):
                preload_dlls()
            available = ort.get_available_providers()
            if (requested == "auto" or requested.startswith("cuda")) and "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif requested in ("auto", "coreml", "mps") and "CoreMLExecutionProvider" in available:
                providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            session_factory = ort.InferenceSession
        else:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if requested.startswith("cuda")
                else ["CPUExecutionProvider"]
            )

        self.session = session_factory(str(weights_path), providers=providers)
        actual_providers = (
            self.session.get_providers()
            if hasattr(self.session, "get_providers")
            else providers
        )
        if requested.startswith("cuda") and "CUDAExecutionProvider" not in actual_providers:
            raise RuntimeError(
                "CUDA was explicitly requested for ONNX inference, but the session "
                f"fell back to providers: {actual_providers}"
            )
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"Expected one ONNX input, found {len(inputs)}")
        self.input_name = inputs[0].name
        input_shape = getattr(inputs[0], "shape", None) or []
        first_dimension = input_shape[0] if input_shape else None
        self.fixed_batch_size = first_dimension if isinstance(first_dimension, int) and first_dimension > 0 else None
        self.image_size = image_size
        self.mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        self.std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

    def _prepare(self, image: ImageInput) -> np.ndarray:
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or 0 in image.shape[:2]:
                raise ValueError("ONNX image arrays must be non-empty uint8 BGR images")
            bgr = image
            source = "image array"
        else:
            source = str(image)
            bgr = cv2.imread(source)
        if bgr is None:
            raise ValueError(f"Cannot read image: {source}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        normalized = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.transpose(normalized, (2, 0, 1)).astype(np.float32)

    def _run_batch(self, batch: np.ndarray) -> np.ndarray:
        outputs = self.session.run(None, {self.input_name: batch})
        if not outputs:
            raise ValueError("ONNX model returned no outputs")
        scores = np.asarray(outputs[0], dtype=np.float32)
        if scores.ndim != 2 or scores.shape[1] != NUM_CLASSES:
            raise ValueError(f"Expected ONNX output shape (N, {NUM_CLASSES}), got {scores.shape}")
        return scores

    def __call__(self, images: Sequence[ImageInput]) -> np.ndarray:
        if not images:
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        prepared = np.stack([self._prepare(image) for image in images])
        # Some exported classifiers advertise a dynamic batch dimension while
        # retaining internal reshape operations that only work for batch 1.
        # A frame contains few faces, so use the conservative size for unknown
        # batch dimensions and preserve explicit fixed batch sizes when present.
        runtime_batch_size = self.fixed_batch_size or 1
        chunks: list[np.ndarray] = []
        for start in range(0, len(prepared), runtime_batch_size):
            chunk = prepared[start : start + runtime_batch_size]
            real_size = len(chunk)
            if real_size < runtime_batch_size:
                padding = np.repeat(chunk[-1:], runtime_batch_size - real_size, axis=0)
                chunk = np.concatenate((chunk, padding), axis=0)
            chunks.append(self._run_batch(chunk)[:real_size])
        scores = np.concatenate(chunks, axis=0)

        looks_like_probabilities = (
            np.all(scores >= 0)
            and np.all(scores <= 1)
            and np.allclose(scores.sum(axis=1), 1.0, atol=1e-4)
        )
        return scores if looks_like_probabilities else _softmax(scores)
