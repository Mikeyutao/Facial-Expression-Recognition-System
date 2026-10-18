"""Dataset discovery shared by YOLO and CNN evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from emotion_recognition.YOLO_train.labels import CLASS_TO_ID, canonical_label


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


@dataclass(frozen=True)
class ImageSample:
    path: Path
    target: int
    label: str


def collect_image_samples(data_dir: str | Path) -> list[ImageSample]:
    """Collect images from one class-folder split in stable order.

    Folder aliases such as ``Happiness``, ``Sadness`` and ``angry`` are mapped
    into the project's fixed seven-class order. Unsupported non-empty class
    folders are rejected so that samples cannot silently disappear.
    """
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Evaluation dataset directory not found: {root}")

    samples: list[ImageSample] = []
    unsupported: list[str] = []
    present_labels: set[str] = set()

    for class_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name.lower()):
        images = sorted(
            (path for path in class_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: str(path.relative_to(root)).lower(),
        )
        if not images:
            continue
        try:
            label = canonical_label(class_dir.name)
        except ValueError:
            unsupported.append(class_dir.name)
            continue

        present_labels.add(label)
        target = CLASS_TO_ID[label]
        samples.extend(ImageSample(path, target, label) for path in images)

    if unsupported:
        raise ValueError(
            "Unsupported non-empty class folders in evaluation split: "
            + ", ".join(sorted(unsupported))
        )
    if not samples:
        raise ValueError(f"No supported image files found in: {root}")

    missing = sorted(set(CLASS_TO_ID) - present_labels)
    if missing:
        raise ValueError(
            "Evaluation split must contain all seven classes; missing: "
            + ", ".join(missing)
        )
    return samples
