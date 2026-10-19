#!/usr/bin/env python3
"""Load and validate held-out test dataset configuration.

The configuration records repository-relative test paths and maps each source
dataset's folder names to the project's fixed seven-class model interface.
Dataset images remain local and are never read unless ``--validate-data`` is
requested.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


PROJECT_CLASS_ORDER = (
    "Neutral",
    "Happy",
    "Sad",
    "Surprise",
    "Fear",
    "Disgust",
    "Anger",
)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "test_data_config.json"
DEFAULT_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TestDatasetConfig:
    """Resolved configuration for one held-out test dataset."""

    key: str
    display_name: str
    test_root: Path
    class_order: tuple[str, ...]
    class_folders: tuple[str, ...]

    def ordered_class_directories(self) -> tuple[Path, ...]:
        """Return class directories in model-output order."""
        return tuple(self.test_root / folder for folder in self.class_folders)


def _repository_relative_path(value: object, field_name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field_name} must be a safe repository-relative path")
    return path


def _read_payload(config_path: str | Path) -> dict:
    path = Path(config_path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Test data configuration not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in test data configuration: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Test data configuration must contain a JSON object")
    return payload


def available_datasets(config_path: str | Path = DEFAULT_CONFIG_PATH) -> tuple[str, ...]:
    """Return configured dataset keys in stable order."""
    payload = _read_payload(config_path)
    datasets = payload.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Test data configuration must define at least one dataset")
    return tuple(datasets)


def load_test_dataset_config(
    dataset: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    repository_root: str | Path = DEFAULT_REPOSITORY_ROOT,
) -> TestDatasetConfig:
    """Load one dataset and enforce the shared class-order contract."""
    payload = _read_payload(config_path)
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported test data configuration schema version")

    class_order = payload.get("class_order")
    if class_order != list(PROJECT_CLASS_ORDER):
        raise ValueError(
            "class_order must exactly match the project model interface: "
            + ", ".join(PROJECT_CLASS_ORDER)
        )

    datasets = payload.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Test data configuration must define at least one dataset")

    matches = [key for key in datasets if key.casefold() == dataset.casefold()]
    if not matches:
        raise ValueError(
            f"Unknown test dataset {dataset!r}; choose from: "
            + ", ".join(datasets)
        )
    key = matches[0]
    entry = datasets[key]
    if not isinstance(entry, dict):
        raise ValueError(f"Dataset entry {key!r} must be a JSON object")

    display_name = entry.get("display_name")
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError(f"Dataset {key!r} must define display_name")

    relative_root = _repository_relative_path(
        entry.get("test_root"), f"datasets.{key}.test_root"
    )
    folder_map = entry.get("class_folders")
    if not isinstance(folder_map, dict) or set(folder_map) != set(PROJECT_CLASS_ORDER):
        raise ValueError(
            f"Dataset {key!r} class_folders must map every project class exactly once"
        )

    class_folders = tuple(folder_map[label] for label in PROJECT_CLASS_ORDER)
    if any(not isinstance(folder, str) or not folder.strip() for folder in class_folders):
        raise ValueError(f"Dataset {key!r} class folder names must be non-empty strings")
    if any(Path(folder).name != folder or folder in {".", ".."} for folder in class_folders):
        raise ValueError(f"Dataset {key!r} class folder names must be single directories")
    if len({folder.casefold() for folder in class_folders}) != len(class_folders):
        raise ValueError(f"Dataset {key!r} class folder names must be unique")

    root = Path(repository_root).expanduser().resolve()
    return TestDatasetConfig(
        key=key,
        display_name=display_name,
        test_root=root / relative_root,
        class_order=PROJECT_CLASS_ORDER,
        class_folders=class_folders,
    )


def validate_test_split(config: TestDatasetConfig) -> dict[str, int]:
    """Validate one local split and return image counts in class-ID order."""
    if not config.test_root.is_dir():
        raise FileNotFoundError(f"Test dataset directory not found: {config.test_root}")

    directories = {
        path.name.casefold(): path
        for path in config.test_root.iterdir()
        if path.is_dir()
    }
    counts: dict[str, int] = {}
    expected_names = {folder.casefold() for folder in config.class_folders}

    for label, folder in zip(config.class_order, config.class_folders):
        class_dir = directories.get(folder.casefold())
        if class_dir is None:
            raise ValueError(f"Missing test class directory for {label}: {folder}")
        count = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if count == 0:
            raise ValueError(f"Test class directory contains no supported images: {class_dir}")
        counts[label] = count

    unsupported = []
    for name, directory in directories.items():
        if name in expected_names:
            continue
        if any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in directory.rglob("*")
        ):
            unsupported.append(directory.name)
    if unsupported:
        raise ValueError(
            "Unsupported non-empty class directories: " + ", ".join(sorted(unsupported))
        )
    return counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Show or validate a configured held-out test dataset"
    )
    parser.add_argument("--dataset", required=True, help="Configured dataset key")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Test data configuration JSON file",
    )
    parser.add_argument(
        "--repository-root",
        default=str(DEFAULT_REPOSITORY_ROOT),
        help="Repository root used to resolve relative dataset paths",
    )
    parser.add_argument(
        "--validate-data",
        action="store_true",
        help="Check local folders and require at least one image per class",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_test_dataset_config(
        args.dataset,
        config_path=args.config,
        repository_root=args.repository_root,
    )
    print(f"Dataset: {config.display_name} ({config.key})")
    print(f"Test root: {config.test_root}")
    print("Class order:")
    for class_id, (label, folder) in enumerate(
        zip(config.class_order, config.class_folders)
    ):
        print(f"  {class_id}: {label} -> {folder}")

    if args.validate_data:
        counts = validate_test_split(config)
        print("Image counts:")
        for class_id, label in enumerate(config.class_order):
            print(f"  {class_id}: {label} = {counts[label]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
