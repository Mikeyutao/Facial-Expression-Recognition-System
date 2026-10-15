#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Limit each dataset class by backing up and removing excess images."""

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}


def list_class_folders(data_path):
    """Return visible class directories, excluding backups made by this script."""
    return sorted(
        path for path in data_path.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and not path.name.endswith("_backup")
    )


def list_images(class_folder):
    """Return supported images in stable filename order."""
    return sorted(
        path for path in class_folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_inputs(data_dir, max_samples):
    data_path = Path(data_dir).expanduser().resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_path}")
    if max_samples <= 0:
        raise ValueError("max_samples must be greater than zero")
    return data_path


def preview_balance(data_dir, max_samples=15000):
    """Print the planned removals without changing the dataset."""
    data_path = validate_inputs(data_dir, max_samples)
    class_folders = list_class_folders(data_path)

    print("Dry-run mode: no files will be changed")
    print("=" * 60)
    for class_folder in class_folders:
        total_images = len(list_images(class_folder))
        remove_count = max(0, total_images - max_samples)
        print(
            f"{class_folder.name:15s}: {total_images:6d} images; "
            f"would remove {remove_count:6d}"
        )
    print("=" * 60)


def balance_dataset(data_dir, max_samples=15000, seed=42):
    """Back up and remove images above the per-class sample limit."""
    data_path = validate_inputs(data_dir, max_samples)
    class_folders = list_class_folders(data_path)
    rng = random.Random(seed)

    print(f"Dataset directory: {data_path}")
    print(f"Maximum samples per class: {max_samples}")
    print("=" * 60)
    print(f"Found {len(class_folders)} class directories:")
    for folder in class_folders:
        print(f"  - {folder.name}")

    for class_folder in class_folders:
        print(f"\nProcessing class: {class_folder.name}")
        image_files = list_images(class_folder)
        total_images = len(image_files)
        print(f"  Original image count: {total_images}")

        if total_images <= max_samples:
            print("  Count is within the limit; no changes needed")
            continue

        images_to_keep = set(rng.sample(image_files, max_samples))
        images_to_remove = [path for path in image_files if path not in images_to_keep]
        backup_dir = class_folder.parent / f"{class_folder.name}_backup"
        backup_dir.mkdir(exist_ok=True)

        print(f"  Backing up and removing {len(images_to_remove)} excess images")
        print(f"  Backup directory: {backup_dir}")

        for image_path in images_to_remove:
            backup_path = backup_dir / image_path.name
            counter = 1
            while backup_path.exists():
                backup_path = backup_dir / (
                    f"{image_path.stem}_{counter}{image_path.suffix}"
                )
                counter += 1
            shutil.copy2(image_path, backup_path)

        deleted_count = 0
        for image_path in images_to_remove:
            try:
                image_path.unlink()
                deleted_count += 1
            except OSError as exc:
                print(f"  Failed to remove {image_path.name}: {exc}")

        final_count = len(list_images(class_folder))
        print(f"  Removed {deleted_count} images; final image count: {final_count}")

    print("\n" + "=" * 60)
    print("Dataset balancing complete")
    print("\nFinal statistics:")
    print("-" * 40)
    for class_folder in class_folders:
        print(f"{class_folder.name:15s}: {len(list_images(class_folder)):6d} images")
    print("-" * 40)


def main():
    parser = argparse.ArgumentParser(
        description="Limit each image class to a maximum sample count."
    )
    parser.add_argument("--data_dir", default=".", help="Dataset root directory")
    parser.add_argument(
        "--max_samples", type=int, default=15000,
        help="Maximum samples per class (default: 15000)",
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Report planned removals without changing files",
    )
    args = parser.parse_args()

    try:
        if args.dry_run:
            preview_balance(args.data_dir, args.max_samples)
        else:
            balance_dataset(args.data_dir, args.max_samples, args.seed)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
