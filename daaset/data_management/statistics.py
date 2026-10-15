#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Report per-class counts and optional resolution statistics for datasets."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def validate_dataset_root(root_path):
    root_path = Path(root_path).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root_path}")
    return root_path


def count_classes(root_path):
    """Return an ordered mapping of class names to image filenames."""
    root_path = validate_dataset_root(root_path)
    stats = {}
    for class_path in sorted(root_path.iterdir()):
        if not class_path.is_dir() or class_path.name.startswith("."):
            continue
        stats[class_path.name] = sorted(
            path.name for path in class_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return stats


def count_resolutions(root_path):
    """Count image resolutions across all classes in a dataset."""
    root_path = validate_dataset_root(root_path)
    resolution_stats = {}
    total_images = 0

    for class_name, image_names in count_classes(root_path).items():
        for image_name in image_names:
            image_path = root_path / class_name / image_name
            try:
                with Image.open(image_path) as image:
                    resolution = f"{image.width}x{image.height}"
                resolution_stats[resolution] = resolution_stats.get(resolution, 0) + 1
                total_images += 1
            except (OSError, ValueError) as exc:
                print(f"Warning: could not read {image_path}: {exc}")

    return resolution_stats, total_images


def pick_random_images(stats, seed=42):
    """Choose one reproducible image from each non-empty class."""
    rng = random.Random(seed)
    return {
        class_name: rng.choice(files)
        for class_name, files in stats.items()
        if files
    }


def make_show_image(choices, root_path, save_path="train_images_show.png"):
    """Create a preview grid from the selected class images."""
    root_path = validate_dataset_root(root_path)
    if not choices:
        raise ValueError("Cannot create a preview because no images were found")

    font = ImageFont.load_default()
    tile_size = 256
    margin = 20
    columns = 4
    class_names = list(choices)
    rows = (len(class_names) + columns - 1) // columns
    width = columns * tile_size + (columns + 1) * margin
    height = rows * tile_size + (rows + 1) * margin + 40

    canvas = Image.new("RGB", (width, height), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    for index, class_name in enumerate(class_names):
        image_path = root_path / class_name / choices[class_name]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB").resize((tile_size, tile_size))

        row = index // columns
        column = index % columns
        x = margin + column * (tile_size + margin)
        y = margin + row * (tile_size + margin)
        canvas.paste(image, (x, y))
        draw.text((x, y - 14), class_name, fill=(255, 255, 255), font=font)

    save_path = Path(save_path).expanduser()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)
    print(f"Preview image saved to: {save_path.resolve()}")


def print_statistics(label, root_path, include_resolutions=False):
    """Print class counts and optional resolution counts for one split."""
    stats = count_classes(root_path)
    print(f"\n===== {label} Dataset Statistics =====")
    total = 0
    for class_name, files in stats.items():
        print(f"{class_name:15s}: {len(files):6d}")
        total += len(files)
    print("-" * 40)
    print(f"Total Images: {total}")

    if include_resolutions:
        resolution_stats, readable_total = count_resolutions(root_path)
        print(f"\n===== {label} Resolution Statistics =====")
        for resolution, count in sorted(resolution_stats.items()):
            percentage = count / readable_total * 100 if readable_total else 0
            print(f"{resolution:15s}: {count:6d} ({percentage:.2f}%)")
        print("-" * 40)
        print(f"Readable Images: {readable_total}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Report image counts for training, test, and validation splits."
    )
    parser.add_argument("--train-root", help="Training dataset directory")
    parser.add_argument("--test-root", help="Test dataset directory")
    parser.add_argument("--val-root", help="Validation dataset directory")
    parser.add_argument(
        "--resolutions", action="store_true",
        help="Also inspect and report image resolutions",
    )
    parser.add_argument(
        "--preview-output",
        help="Optional path for a preview grid generated from training images",
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for preview selection (default: 42)")
    args = parser.parse_args()

    splits = [
        ("Train", args.train_root),
        ("Test", args.test_root),
        ("Validation", args.val_root),
    ]
    if not any(root for _, root in splits):
        parser.error("provide at least one dataset root")
    if args.preview_output and not args.train_root:
        parser.error("--preview-output requires --train-root")

    try:
        train_stats = None
        for label, root_path in splits:
            if root_path:
                stats = print_statistics(label, root_path, args.resolutions)
                if label == "Train":
                    train_stats = stats

        if args.preview_output:
            choices = pick_random_images(train_stats, args.seed)
            make_show_image(choices, args.train_root, args.preview_output)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
