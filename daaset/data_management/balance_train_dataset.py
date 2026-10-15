#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Create a balanced copy of a class-folder image dataset."""

import argparse
import random
import shutil
from pathlib import Path

VALID_EXTS = {".jpg", ".jpeg", ".png"}


def balance_dataset(src_root, dst_root, max_per_class=4000, seed=42):
    """Copy at most ``max_per_class`` images from each class directory."""
    src_root = Path(src_root).expanduser().resolve()
    dst_root = Path(dst_root).expanduser().resolve()

    if not src_root.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {src_root}")
    if max_per_class <= 0:
        raise ValueError("max_per_class must be greater than zero")
    if dst_root == src_root or dst_root.is_relative_to(src_root):
        raise ValueError("Destination must be outside the source dataset directory")

    class_dirs = sorted(
        path for path in src_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    dst_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    print("===== Balancing Train Dataset =====")

    for src_cls_dir in class_dirs:
        dst_cls_dir = dst_root / src_cls_dir.name
        dst_cls_dir.mkdir(exist_ok=True)

        images = sorted(
            path for path in src_cls_dir.iterdir()
            if path.is_file() and path.suffix.lower() in VALID_EXTS
        )
        num_total = len(images)

        if num_total > max_per_class:
            images = rng.sample(images, max_per_class)
        else:
            images = list(images)

        for src_path in images:
            shutil.copy2(src_path, dst_cls_dir / src_path.name)

        print(f"{src_cls_dir.name:<10s}: {len(images):5d} / {num_total:6d}")

    print("-----------------------------------")
    print("Balanced dataset created at:")
    print(dst_root)


def main():
    parser = argparse.ArgumentParser(
        description="Create a balanced copy with a maximum number of images per class."
    )
    parser.add_argument("--src-root", required=True, help="Source dataset directory")
    parser.add_argument("--dst-root", required=True, help="Destination dataset directory")
    parser.add_argument(
        "--max-per-class", type=int, default=4000,
        help="Maximum images copied per class (default: 4000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed used for reproducible sampling (default: 42)",
    )
    args = parser.parse_args()

    try:
        balance_dataset(args.src_root, args.dst_root, args.max_per_class, args.seed)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
