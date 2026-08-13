# tracking_analysis/data/splitter.py
"""
Preparation of YOLO datasets: train/validation split, label validation, and data.yaml generation.
"""

from pathlib import Path
import shutil
import random


def setup_directories(output_dir: Path) -> dict:
    """Creates the YOLO directory structure and returns the paths."""
    dirs = {
        "images_train": output_dir / "images" / "train",
        "images_val": output_dir / "images" / "val",
        "labels_train": output_dir / "labels" / "train",
        "labels_val": output_dir / "labels" / "val",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def read_classes(classes_file: Path) -> list[str]:
    """Reads the classes.txt file and returns the list of names."""
    if not classes_file.exists():
        raise FileNotFoundError(
            f"classes.txt file not found in: {classes_file}\n"
            "This file is required to generate data.yaml with all classes."
        )
    with open(classes_file, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f.readlines() if line.strip()]
    if not class_names:
        raise ValueError("classes.txt is empty.")
    return class_names


def validate_label_file(label_path: Path, num_classes: int) -> tuple[list[str], set[int]]:
    """
    Validates if the label is in YOLO format: class_id x_center y_center width height.
    Returns a list of errors (if any) and a set of found classes.
    """
    invalid_lines = []
    used_classes = set()

    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line_number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            invalid_lines.append(f"Line {line_number}: expected 5 values, got {len(parts)}")
            continue
        try:
            class_id = int(float(parts[0]))
            values = [float(v) for v in parts[1:]]
        except ValueError:
            invalid_lines.append(f"Line {line_number}: invalid values: {line}")
            continue
        if class_id < 0 or class_id >= num_classes:
            invalid_lines.append(f"Line {line_number}: class_id {class_id} does not exist in classes.txt")
            continue
        for v in values:
            if v < 0 or v > 1:
                invalid_lines.append(f"Line {line_number}: coordinate out of 0-1 range: {line}")
                break
        else:
            used_classes.add(class_id)

    return invalid_lines, used_classes


def process_and_copy_split(
    files: list[Path],
    labels_src: Path,
    img_out_dir: Path,
    label_out_dir: Path,
    num_classes: int,
) -> tuple[int, list[str], set[int]]:
    """Copies images and labels while validating them, returning success metrics."""
    copied = 0
    missing_labels = []
    used_classes = set()

    for img_path in files:
        label_path = labels_src / f"{img_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(img_path.name)
            print(f"No label for: {img_path.name}")
            continue

        invalid_lines, current_used_classes = validate_label_file(label_path, num_classes)
        if invalid_lines:
            print(f"\n[WARNING] Issues in label: {label_path.name}")
            for err in invalid_lines:
                print(f"  - {err}")

        used_classes.update(current_used_classes)
        shutil.copy2(img_path, img_out_dir / img_path.name)
        shutil.copy2(label_path, label_out_dir / label_path.name)
        copied += 1

    return copied, missing_labels, used_classes


def generate_data_yaml(output_dir: Path, class_names: list[str]) -> Path:
    """Creates the data.yaml file required by Ultralytics."""
    data_yaml = output_dir / "data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        f.write(f"path: {output_dir.resolve().as_posix()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write("names:\n")
        for idx, name in enumerate(class_names):
            f.write(f"  {idx}: {name}\n")
    return data_yaml


def prepare_yolo_dataset(
    source_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> None:
    """Reads raw images, processes splits, and formats everything for YOLO training."""
    src = Path(source_dir)
    out = Path(output_dir)

    images_src = src / "images"
    labels_src = src / "labels"
    classes_file = src / "classes.txt"

    dirs = setup_directories(out)
    class_names = read_classes(classes_file)
    num_classes = len(class_names)

    print("Classes found:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name}")

    image_files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_files.extend(images_src.glob(ext))

    if not image_files:
        raise FileNotFoundError(f"No images found in: {images_src}")

    random.seed(seed)
    random.shuffle(image_files)
    split_idx = int(len(image_files) * train_ratio)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    print("\nProcessing Train data...")
    train_copied, train_missing, train_used = process_and_copy_split(
        train_files, labels_src, dirs["images_train"], dirs["labels_train"], num_classes
    )
    print("Processing Validation data...")
    val_copied, val_missing, val_used = process_and_copy_split(
        val_files, labels_src, dirs["images_val"], dirs["labels_val"], num_classes
    )

    yaml_path = generate_data_yaml(out, class_names)
    all_used_classes = train_used.union(val_used)
    total_missing = len(train_missing) + len(val_missing)

    print("\n" + "=" * 50)
    print("Dataset successfully organized!")
    print("=" * 50)
    print(f"Total images processed: {len(image_files)}")
    print(f"Train copied: {train_copied}")
    print(f"Val copied: {val_copied}")
    print(f"Missing labels: {total_missing}")
    print(f"data.yaml: {yaml_path}")

    print("\nClasses used in labels:")
    for class_id in sorted(all_used_classes):
        print(f"  {class_id}: {class_names[class_id]}")

    unused_classes = set(range(num_classes)) - all_used_classes
    if unused_classes:
        print("\n[WARNING] Classes present in classes.txt but not used in any label:")
        for class_id in sorted(unused_classes):
            print(f"  {class_id}: {class_names[class_id]}")