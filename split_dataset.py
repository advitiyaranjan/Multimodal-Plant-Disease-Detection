"""
Split a class-folder image dataset into train/val/test folders.

Example:
    python split_dataset.py --source "D:/plant disease/plantvillage_dataset/PlantVillage/train" --output "D:/plant disease/plantvillage_dataset/PlantVillage_split"
"""

import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def parse_args():
    parser = argparse.ArgumentParser(description="Split image folders into train/val/test.")
    parser.add_argument("--source", required=True, help="Folder containing class subfolders.")
    parser.add_argument("--output", required=True, help="Output folder for train/val/test.")
    parser.add_argument("--train", type=float, default=0.8, help="Training split ratio.")
    parser.add_argument("--val", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--test", type=float, default=0.1, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying them.")
    return parser.parse_args()


def split_files(files, train_ratio, val_ratio):
    train_count = int(len(files) * train_ratio)
    val_count = int(len(files) * val_ratio)
    train_files = files[:train_count]
    val_files = files[train_count:train_count + val_count]
    test_files = files[train_count + val_count:]
    return {"train": train_files, "val": val_files, "test": test_files}


def main():
    args = parse_args()

    if abs((args.train + args.val + args.test) - 1.0) > 1e-6:
        raise ValueError("--train, --val, and --test must add up to 1.0")

    source = Path(args.source)
    output = Path(args.output)

    if not source.exists():
        raise FileNotFoundError(f"Source folder does not exist: {source}")

    random.seed(args.seed)
    operation = shutil.move if args.move else shutil.copy2
    totals = {"train": 0, "val": 0, "test": 0}

    for class_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        files = [path for path in class_dir.iterdir() if path.suffix in IMAGE_EXTENSIONS]
        random.shuffle(files)

        for split_name, split_files_for_class in split_files(files, args.train, args.val).items():
            target_dir = output / split_name / class_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)

            for file_path in split_files_for_class:
                operation(str(file_path), str(target_dir / file_path.name))

            totals[split_name] += len(split_files_for_class)

    print("Dataset split complete:")
    print(f"  train: {totals['train']}")
    print(f"  val:   {totals['val']}")
    print(f"  test:  {totals['test']}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
