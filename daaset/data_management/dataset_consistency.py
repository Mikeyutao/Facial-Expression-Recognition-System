#!/usr/bin/env python3
"""Check that different dataset inputs share one model-facing contract."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from emotion_recognition.YOLO_train.labels import (
    CLASS_NAMES,
    CLASS_TO_ID,
    canonical_label,
)
from evaluation.dataset import (
    IMAGE_EXTENSIONS as EVALUATION_IMAGE_EXTENSIONS,
    collect_image_samples,
)

from .test_data_config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_REPOSITORY_ROOT,
    IMAGE_EXTENSIONS,
    PROJECT_CLASS_ORDER,
    available_datasets,
    load_test_dataset_config,
    validate_test_split,
)


@dataclass(frozen=True)
class DatasetConsistencyResult:
    """One dataset's verified mapping into the shared model interface."""

    key: str
    display_name: str
    test_root: Path
    folder_mapping: tuple[tuple[str, int, str], ...]
    image_counts: dict[str, int] | None = None


def validate_shared_contract() -> None:
    """Ensure data configuration, YOLO labels, and evaluation agree."""
    if PROJECT_CLASS_ORDER != tuple(CLASS_NAMES):
        raise ValueError(
            "M1 data configuration and the shared model class order do not match"
        )
    expected_ids = {label: class_id for class_id, label in enumerate(CLASS_NAMES)}
    if CLASS_TO_ID != expected_ids:
        raise ValueError("The shared class-to-ID mapping is not contiguous from 0 to 6")
    if IMAGE_EXTENSIONS != EVALUATION_IMAGE_EXTENSIONS:
        raise ValueError(
            "M1 validation and unified evaluation accept different image extensions"
        )


def check_dataset_consistency(
    dataset_keys: list[str] | tuple[str, ...] | None = None,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    repository_root: str | Path = DEFAULT_REPOSITORY_ROOT,
    validate_data: bool = False,
) -> list[DatasetConsistencyResult]:
    """Validate configured datasets and optionally inspect their local files."""
    validate_shared_contract()
    selected = tuple(dataset_keys or available_datasets(config_path))
    if not selected:
        raise ValueError("Select at least one configured dataset")
    if len({key.casefold() for key in selected}) != len(selected):
        raise ValueError("Dataset selection contains duplicate keys")

    results: list[DatasetConsistencyResult] = []
    for key in selected:
        config = load_test_dataset_config(
            key,
            config_path=config_path,
            repository_root=repository_root,
        )
        folder_mapping: list[tuple[str, int, str]] = []
        for expected_label, folder in zip(config.class_order, config.class_folders):
            resolved_label = canonical_label(folder)
            if resolved_label != expected_label:
                raise ValueError(
                    f"Dataset {config.key!r} maps folder {folder!r} to "
                    f"{resolved_label!r}, expected {expected_label!r}"
                )
            folder_mapping.append(
                (folder, CLASS_TO_ID[resolved_label], resolved_label)
            )

        counts = None
        if validate_data:
            counts = validate_test_split(config)
            samples = collect_image_samples(config.test_root)
            evaluation_counts = {label: 0 for label in PROJECT_CLASS_ORDER}
            for sample in samples:
                expected_id = CLASS_TO_ID[sample.label]
                if sample.target != expected_id:
                    raise ValueError(
                        f"Evaluation assigned class ID {sample.target} to "
                        f"{sample.label!r}; expected {expected_id}"
                    )
                evaluation_counts[sample.label] += 1
            if evaluation_counts != counts:
                raise ValueError(
                    f"Dataset {config.key!r} produces different image counts in "
                    "M1 validation and unified evaluation"
                )

        results.append(
            DatasetConsistencyResult(
                key=config.key,
                display_name=config.display_name,
                test_root=config.test_root,
                folder_mapping=tuple(folder_mapping),
                image_counts=counts,
            )
        )

    reference = tuple((class_id, label) for class_id, label in enumerate(CLASS_NAMES))
    for result in results:
        signature = tuple(
            (class_id, label) for _, class_id, label in result.folder_mapping
        )
        if signature != reference:
            raise ValueError(
                f"Dataset {result.key!r} does not match the shared class-ID order"
            )
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Check class and input consistency across configured datasets"
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset key to check; repeat to select multiple (default: all)",
    )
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
        help="Validate local folders and compare discovered samples",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    results = check_dataset_consistency(
        args.datasets,
        config_path=args.config,
        repository_root=args.repository_root,
        validate_data=args.validate_data,
    )
    print("Dataset input consistency: PASS")
    print("Shared class order:")
    for class_id, label in enumerate(PROJECT_CLASS_ORDER):
        print(f"  {class_id}: {label}")
    print("Datasets:")
    for result in results:
        print(f"  {result.display_name} ({result.key})")
        print(f"    Test root: {result.test_root}")
        for folder, class_id, label in result.folder_mapping:
            suffix = ""
            if result.image_counts is not None:
                suffix = f", {result.image_counts[label]} images"
            print(f"    {folder} -> {class_id}: {label}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
