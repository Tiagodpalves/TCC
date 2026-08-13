# tracking_analysis/pipelines/train_dog_detector.py
"""
Training of YOLO detector specialized in dogs using filtered COCO dataset.
Assumes the dataset is already prepared in datasets/coco-dog (YOLO format, class 0).
"""

import yaml
from pathlib import Path
from ultralytics import YOLO


def validate_dataset(dataset_root: Path) -> None:
    """Checks if the dataset structure is correct."""
    for split in ("train", "val"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split

        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(
                f"{split} directory not found in {dataset_root}. "
                "Run tools/download_coco_dog.py first."
            )

        images = {p.stem for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        labels = {p.stem for p in label_dir.glob("*.txt")}

        if not images:
            raise ValueError(f"No images in {image_dir}")

        missing = images - labels
        if missing:
            print(f"[WARNING] {len(missing)} image(s) missing label in split '{split}'.")

        invalid_labels = []
        for label_path in label_dir.glob("*.txt"):
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                values = line.split()
                if len(values) != 5:
                    invalid_labels.append(f"{label_path}:{line_number} expected 5 values, got {len(values)}")
                    continue
                try:
                    class_id = int(values[0])
                    coords = [float(v) for v in values[1:]]
                except ValueError:
                    invalid_labels.append(f"{label_path}:{line_number} contains invalid values")
                    continue
                if class_id != 0:
                    invalid_labels.append(f"{label_path}:{line_number} class {class_id} (expected 0)")
                if any(v < 0 or v > 1 for v in coords):
                    invalid_labels.append(f"{label_path}:{line_number} coordinates out of 0-1 range")
        if invalid_labels:
            raise ValueError(f"Invalid labels found:\n" + "\n".join(invalid_labels[:20]))

        print(f"[OK] {split}: {len(images)} images, {len(labels)} valid labels")


def create_dataset_yaml(dataset_root: Path, output_yaml: Path) -> Path:
    """Generates the dataset configuration YAML file."""
    config = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "dog"},
    }
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(output_yaml, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    return output_yaml


def train_dog_detector(
    base_model: str = "yolo11n.pt",
    dataset_root: str = "datasets/coco-dog",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    workers: int = 8,
    patience: int = 20,
    save_period: int = 10,
    project: str = "models/dog_detector",
    name: str = "train",
) -> Path:
    """
    Trains a YOLO detector specialized in dogs.
    Returns the path to the best model (best.pt).
    """
    dataset_root = Path(dataset_root).resolve()
    yaml_path = dataset_root / "coco_dog.yaml"

    # Validate dataset and create YAML (if it does not exist)
    validate_dataset(dataset_root)
    if not yaml_path.exists():
        create_dataset_yaml(dataset_root, yaml_path)

    # Load base model (pre-trained)
    model = YOLO(base_model)

    # Recommended augmentations (flipud=0, mixup=0, copy_paste=0)
    augmentations = {
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 2.0,
        "perspective": 0.0005,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.4,
    }

    # Training
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=project,
        name=name,
        exist_ok=True,
        patience=patience,
        save_period=save_period,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        val=True,
        plots=True,
        save=True,
        **augmentations,
    )

    best_pt = Path(project) / name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed, but {best_pt} was not found.")
    print(f"✅ Best model saved to: {best_pt}")
    return best_pt