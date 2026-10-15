#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Randomly copy a reproducible image subset to another directory."""

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif"}


def select_and_copy_images(src_folder, dst_folder, num_images, seed=42):
    """Select and copy up to ``num_images`` images from a directory."""
    src_folder = Path(src_folder).expanduser().resolve()
    dst_folder = Path(dst_folder).expanduser().resolve()

    if not src_folder.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src_folder}")
    if num_images < 0:
        raise ValueError("num_images must be zero or greater")
    if src_folder == dst_folder:
        raise ValueError("Source and destination directories must be different")

    dst_folder.mkdir(parents=True, exist_ok=True)
    image_files = sorted(
        path for path in src_folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(image_files) <= num_images:
        selected_images = image_files
        print(
            f"The source contains {len(image_files)} images, so all images will be copied."
        )
    else:
        selected_images = random.Random(seed).sample(image_files, num_images)
        print(f"Selected {num_images} of {len(image_files)} source images.")

    for src_path in selected_images:
        dst_path = dst_folder / src_path.name
        if dst_path.exists():
            print(f"Warning: {dst_path} already exists and will be overwritten.")
        shutil.copy2(src_path, dst_path)

    print(f"Copied {len(selected_images)} images to {dst_folder}")
    return selected_images


def main():
    parser = argparse.ArgumentParser(
        description="Randomly copy a reproducible subset of images."
    )
    parser.add_argument("--src_folder", required=True, help="Source image directory")
    parser.add_argument("--dst_folder", required=True, help="Destination directory")
    parser.add_argument("--num_images", type=int, required=True,
                        help="Number of images to copy")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    try:
        select_and_copy_images(
            args.src_folder, args.dst_folder, args.num_images, args.seed
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
