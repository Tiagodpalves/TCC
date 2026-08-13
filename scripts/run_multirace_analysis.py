#!/usr/bin/env python3
"""
Multirace analysis: all models start from Stanford Dogs and are
fine-tuned with different combinations of breeds. Baseline = Stanford + one breed.
No pre-trained model is reused.
"""

import argparse
import sys
import shutil
import random
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from tracking_analysis.pipelines.train_dog_detector import train_dog_detector
from tracking_analysis.pipelines.tracker_comparison import run_tracker_comparison
from tracking_analysis.evaluation.hota import evaluate_hota
from tracking_analysis.config import BEST_TRACKER, IMG_SIZE

EXPECTED_DOGS = {
    "labrador": 6,
    "cavalier": 6,
    "bulldog": 7,
}

DATASETS = {
    "labrador": Path("datasets/labrador"),
    "cavalier": Path("datasets/cavalier"),
    "bulldog": Path("datasets/bulldog"),
}

VIDEOS = {
    "labrador": Path("../Data/raw/first_puppies_labrador.mp4"),
    "cavalier": Path("../Data/raw/second_puppies_cavalier.mp4"),
    "bulldog": Path("../Data/raw/third_puppies_bulldog.mp4"),
}

GROUND_TRUTHS = {
    "labrador": Path("ground_truth/first_puppies_labrador_gt.txt"),
    "cavalier": Path("ground_truth/second_puppies_cavalier_gt.txt"),
    "bulldog": Path("ground_truth/third_puppies_bulldog_gt.txt"),
}

# Common base model for all: Stanford Dogs (without Labrador fine-tuning)
BASE_MODEL = "models/model_stanford/model_stanford_train/weights/best.pt"

# Seed for train/validation split reproducibility
SEED = 42
VAL_RATIO = 0.2


def convert_labels_to_single_class(label_dir: Path, target_class: int = 0):
    for lbl_file in label_dir.glob("*.txt"):
        lines = lbl_file.read_text().strip().splitlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if parts:
                parts[0] = str(target_class)
                new_lines.append(" ".join(parts))
        lbl_file.write_text("\n".join(new_lines))
    print(f"Labels in {label_dir} converted to class {target_class}.")


def prepare_multirace_dataset(output_dir: Path, races: list) -> Path:
    """
    Creates a YOLO dataset (single class dog) combining images and labels of the provided breeds.
    Performs a random 80/20 (train/validation) split with a fixed seed.
    Generates the data.yaml file. If the dataset already exists, simply returns the directory.
    """
    yaml_path = output_dir / "data.yaml"
    if yaml_path.exists():
        print(f"Dataset already exists at {output_dir}. Skipping creation.")
        return output_dir

    # Creates subdirectories
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    # Collects all images from the breeds
    all_images = []
    for race in races:
        src = DATASETS[race]
        if not src.exists():
            raise FileNotFoundError(f"Dataset for breed {race} not found: {src}")
        for img in (src / "images").glob("*"):
            if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                all_images.append((race, img))

    # Shuffles with fixed seed
    random.seed(SEED)
    random.shuffle(all_images)

    # Splits 80% train / 20% validation
    split_idx = int(len(all_images) * (1 - VAL_RATIO))
    train_imgs = all_images[:split_idx]
    val_imgs = all_images[split_idx:]

    # Internal function to copy image and corresponding label
    def copy_to_split(data, split):
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        for race, img in data:
            shutil.copy(img, img_dir / img.name)
            label_path = DATASETS[race] / "labels" / f"{img.stem}.txt"
            if label_path.exists():
                shutil.copy(label_path, lbl_dir / f"{img.stem}.txt")

    copy_to_split(train_imgs, "train")
    copy_to_split(val_imgs, "val")

    # Converts labels to class 0 (dog)
    for split in ["train", "val"]:
        convert_labels_to_single_class(output_dir / "labels" / split, target_class=0)

    # Creates data.yaml
    config = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "dog"},
    }
    import yaml
    with open(yaml_path, "w") as f:
        yaml.dump(config, f)

    print(f"Dataset created at {output_dir} with {len(train_imgs)} train images and {len(val_imgs)} validation images.")
    return output_dir


def train_model(name: str, base_model: str, dataset_root: Path, epochs: int, device: str) -> Path:
    """
    Trains a YOLO model from a YOLO format dataset (with train/val).
    Returns the path to best.pt. Skips training if the model already exists.
    """
    expected_best = Path(f"models/{name}/train/weights/best.pt")
    if expected_best.exists():
        print(f"Model {name} already exists at {expected_best}. Skipping training.")
        return expected_best

    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"File {data_yaml} not found. Run prepare_multirace_dataset first.")

    from ultralytics import YOLO

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=IMG_SIZE,
        batch=16,
        device=device,
        project=f"models/{name}",
        name="train",
        patience=20,
        exist_ok=True,
        # Augmentations (the same ones previously used)
        mosaic=1.0,
        mixup=0.3,
        copy_paste=0.2,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        erasing=0.4,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed, but {best_pt} was not found.")

    # Copies to standard location (models/<name>/train/weights/best.pt)
    expected_best.parent.mkdir(parents=True, exist_ok=True)
    if best_pt != expected_best:
        shutil.copy(best_pt, expected_best)
        print(f"Model copied to {expected_best}")
    else:
        print(f"Model saved to {expected_best}")
    return expected_best


def run_tracking_and_hota(model_path: Path, video_path: Path, output_dir: Path,
                          expected_dogs: int, device: str, ground_truth: Path = None):
    out_track = output_dir / "tracking"
    out_track.mkdir(parents=True, exist_ok=True)

    print(f"Running tracking on video {video_path.name}...")
    run_tracker_comparison(
        video_path=str(video_path),
        model_path=str(model_path),
        trackers=BEST_TRACKER,
        output_dir=str(out_track),
        conf=0.25,
        expected_dogs=expected_dogs,
        device=device,
    )

    if ground_truth and ground_truth.exists():
        out_hota = output_dir / "hota"
        out_hota.mkdir(parents=True, exist_ok=True)
        tracker_csv = out_track / "FastTracker-BEST" / "FastTracker-BEST_frame_level.csv"
        if tracker_csv.exists():
            print(f"Calculating HOTA for {video_path.name}...")
            metrics = evaluate_hota(
                ground_truth_path=str(ground_truth),
                tracker_csv_path=str(tracker_csv),
                output_dir=str(out_hota),
                video_path=str(video_path),
            )
            return metrics
    return None


def main():
    parser = argparse.ArgumentParser(description="FAIR multirace analysis")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    races = list(DATASETS.keys())
    results = []

    # --- Specific baselines (Stanford + single breed) ---
    baseline_models = {}
    for race in races:
        dataset_dir = Path(f"datasets/baseline_{race}")
        if not args.skip_training:
            prepare_multirace_dataset(dataset_dir, [race])
            model_path = train_model(f"baseline_{race}", BASE_MODEL, dataset_dir, args.epochs, args.device)
        else:
            model_path = Path(f"models/baseline_{race}/train/weights/best.pt")
        baseline_models[race] = model_path

    # --- Multirace Model (Stanford + all breeds) ---
    dataset_combined = Path("datasets/multirace")
    if not args.skip_training:
        prepare_multirace_dataset(dataset_combined, races)
        model_multirace = train_model("multirace", BASE_MODEL, dataset_combined, args.epochs, args.device)
    else:
        model_multirace = Path("models/multirace/train/weights/best.pt")

    # --- Leave-One-Out Models (Stanford + two breeds) ---
    loo_models = {}
    for held_out in races:
        train_races = [r for r in races if r != held_out]
        dataset_name = f"loo_no_{held_out}"
        dataset_dir = Path(f"datasets/{dataset_name}")
        if not args.skip_training:
            prepare_multirace_dataset(dataset_dir, train_races)
            model_path = train_model(dataset_name, BASE_MODEL, dataset_dir, args.epochs, args.device)
        else:
            model_path = Path(f"models/{dataset_name}/train/weights/best.pt")
        loo_models[held_out] = model_path

    # --- Tracking and HOTA evaluation ---
    for race in races:
        video = VIDEOS[race]
        gt = GROUND_TRUTHS[race]
        out_base = Path(f"outputs/multirace_analysis/{race}")
        exp_dogs = EXPECTED_DOGS.get(race, 6)

        # Breed-specific baseline
        base_model = baseline_models[race]
        print(f"\n=== Baseline {race} (Stanford + {race}) ===")
        m_base = run_tracking_and_hota(base_model, video, out_base / "baseline",
                                       expected_dogs=exp_dogs, device=args.device, ground_truth=gt)
        if m_base:
            results.append({"Model": f"Baseline ({race})", "Test breed": race, **m_base})

        # Multirace
        print(f"\n=== Multirace (Stanford + all) - {race} ===")
        m_multi = run_tracking_and_hota(model_multirace, video, out_base / "multirace",
                                        expected_dogs=exp_dogs, device=args.device, ground_truth=gt)
        if m_multi:
            results.append({"Model": "Multiracial", "Test breed": race, **m_multi})

        # Leave-One-Out
        loo_model = loo_models[race]
        print(f"\n=== Leave-One-Out (without {race}) ===")
        m_loo = run_tracking_and_hota(loo_model, video, out_base / "leave_one_out",
                                      expected_dogs=exp_dogs, device=args.device, ground_truth=gt)
        if m_loo:
            results.append({"Model": f"Leave-One-Out (without {race})", "Test breed": race, **m_loo})

    df = pd.DataFrame(results)
    output_csv = Path("outputs/multirace_analysis/comparison.csv")
    df.to_csv(output_csv, index=False)
    print(f"\nComparison table saved to {output_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()