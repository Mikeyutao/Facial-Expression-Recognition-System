#!/usr/bin/env python3
"""Verify the runtime dependencies and imports for the integrated project."""

from __future__ import annotations

import importlib
import platform
import sys
from dataclasses import dataclass
from importlib import metadata


MIN_PYTHON = (3, 10)


@dataclass(frozen=True)
class Dependency:
    distribution: str
    import_name: str
    alternative_distributions: tuple[str, ...] = ()


DEPENDENCIES = (
    Dependency("torch", "torch"),
    Dependency("torchvision", "torchvision"),
    Dependency("timm", "timm"),
    Dependency("albumentations", "albumentations"),
    Dependency("numpy", "numpy"),
    Dependency("opencv-python", "cv2"),
    Dependency("pandas", "pandas"),
    Dependency("Pillow", "PIL"),
    Dependency("PyYAML", "yaml"),
    Dependency("matplotlib", "matplotlib"),
    Dependency("scikit-learn", "sklearn"),
    Dependency("seaborn", "seaborn"),
    Dependency("tensorboard", "tensorboard"),
    Dependency("tqdm", "tqdm"),
    Dependency("ultralytics", "ultralytics"),
    Dependency("onnx", "onnx"),
    Dependency("onnxruntime", "onnxruntime", ("onnxruntime-gpu",)),
    Dependency("onnxscript", "onnxscript"),
    Dependency("gradio", "gradio"),
    Dependency("imageio-ffmpeg", "imageio_ffmpeg"),
)


PROJECT_MODULES = (
    "Pytorch_Retinaface.data.config",
    "Pytorch_Retinaface.models.net",
    "Pytorch_Retinaface.models.retinaface",
    "emotion_recognition.YOLO_train.labels",
    "emotion_recognition.backbone_train.preprocess",
    "emotion_recognition.backbone_train.train",
    "evaluation.core",
    "evaluation.dataset",
    "evaluation.predictors",
    "demo.combined.backend.runner",
    "demo.combined.backend.visualization",
    "demo.combined.gradio_app",
    "demo.combined.backend.video_encoding",
    "evaluation.model_comparison",
)


def _version(dependency: Dependency) -> str:
    for distribution in (dependency.distribution, *dependency.alternative_distributions):
        try:
            version = metadata.version(distribution)
            if distribution == dependency.distribution:
                return version
            return f"{version} ({distribution})"
        except metadata.PackageNotFoundError:
            continue
    return "unknown"


def _accelerator_summary(torch_module: object) -> str:
    torch = torch_module
    if torch.cuda.is_available():
        devices = ", ".join(
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        )
        return f"CUDA ({devices})"

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "Apple Metal Performance Shaders (MPS)"

    return "CPU"


def main() -> int:
    failures: list[str] = []

    print("== Runtime ==")
    print(f"Python:     {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"Platform:   {platform.platform()}")
    print(f"Machine:    {platform.machine()}")

    if sys.version_info < MIN_PYTHON:
        failures.append(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is required"
        )

    print("\n== Dependencies ==")
    imported: dict[str, object] = {}
    for dependency in DEPENDENCIES:
        try:
            imported[dependency.import_name] = importlib.import_module(dependency.import_name)
            print(f"[OK]   {dependency.distribution:<18} {_version(dependency)}")
        except Exception as exc:  # Diagnostic command must report every failed import.
            failures.append(f"{dependency.distribution}: {exc}")
            print(f"[FAIL] {dependency.distribution:<18} {exc}")

    torch = imported.get("torch")
    if torch is not None:
        print(f"\nAccelerator: {_accelerator_summary(torch)}")

    onnxruntime = imported.get("onnxruntime")
    if onnxruntime is not None:
        providers = ", ".join(onnxruntime.get_available_providers())
        print(f"ONNX Runtime providers: {providers}")

    print("\n== Project modules ==")
    for module_name in PROJECT_MODULES:
        try:
            importlib.import_module(module_name)
            print(f"[OK]   {module_name}")
        except Exception as exc:  # Diagnostic command must report every failed import.
            failures.append(f"{module_name}: {exc}")
            print(f"[FAIL] {module_name}: {exc}")

    print("\n== Result ==")
    if failures:
        print(f"FAIL ({len(failures)} problem(s))")
        print("Install or repair the dependencies, then run this command again.")
        return 1

    print("PASS - dependencies and integrated project modules are importable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

