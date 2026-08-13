#!/usr/bin/env python3
"""
COMPLETE multirace behavior analysis: Baselines, Multirace, and Leave-One-Out.
Structure analogous to the detectors script.
"""

import argparse
import sys
import shutil
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))

from tracking_analysis.pipelines.behaviour_tracking import process_tracking_and_behavior
from tracking_analysis.config import IMG_SIZE

EXPECTED_DOGS = {
    "labrador": 6,
    "cavalier": 6,
    "bulldog": 7,
}

# Original datasets (contain images/ and labels/ with behavior classes)
DATASETS_ORIG = {
    "labrador": Path("datasets/labrador"),
    "cavalier": Path("datasets/cavalier"),
    "bulldog": Path("datasets/bulldog"),
}

VIDEOS = {
    "labrador": Path("../Data/raw/first_puppies_labrador.mp4"),
    "cavalier": Path("../Data/raw/second_puppies_cavalier.mp4"),
    "bulldog": Path("../Data/raw/third_puppies_bulldog.mp4"),
}

# Base model for behavior (same starting point as detectors)
BASE_MODEL_BEHAVIOUR = "models/model_stanford/model_stanford_train/weights/best.pt"
# Fixed detector (multirace, already validated)
DOG_DETECTOR = "models/multirace/train/weights/best.pt"

# Behavior classes – all will be converted to these 4
NEW_CLASSES = ["Down", "Playing", "Up", "Up/Down"]   # Drinking and Pee will be mapped to Up

def unify_behavior_labels(label_dir: Path):
    """
    Converts labels to the 4 final classes.
    Mapping:
        0 (Down)        -> 0
        1 (Drinking)    -> 2 (Up)
        2 (Playing)     -> 1
        3 (Up)          -> 2
        4 (Up/Down)     -> 3
        5 (Pee)         -> 2 (Up)
    """
    for lbl_file in label_dir.glob("*.txt"):
        lines = lbl_file.read_text().strip().splitlines()
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            cls = int(parts[0])
            if cls in (1, 5):          # Drinking or Pee -> Up
                cls = 3   # temporary to reindex later
            # reindex
            if cls == 0:   new_cls = 0
            elif cls == 2: new_cls = 1
            elif cls == 3: new_cls = 2   # Up (includes converted ones)
            elif cls == 4: new_cls = 3
            else: continue
            new_lines.append(f"{new_cls} {' '.join(parts[1:])}")
        lbl_file.write_text("\n".join(new_lines))
    print(f"Labels in {label_dir} unified to {len(NEW_CLASSES)} classes.")


def prepare_behavior_dataset(output_dir: Path, races: list):
    """Creates behavior dataset in YOLO format, already with unified classes."""
    yaml_path = output_dir / "data.yaml"
    if yaml_path.exists():
        print(f"Behavior dataset at {output_dir} already exists. Skipping creation.")
        return

    # Creates structure
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    for race in races:
        src = DATASETS_ORIG[race]
        if not src.exists():
            raise FileNotFoundError(f"Original dataset for {race} not found: {src}")
        # Copies images
        for img in (src / "images").glob("*"):
            if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                shutil.copy(img, output_dir / "images" / "train" / img.name)
                shutil.copy(img, output_dir / "images" / "val" / img.name)
        # Copies labels (temporary, will be unified)
        for lbl in (src / "labels").glob("*.txt"):
            shutil.copy(lbl, output_dir / "labels" / "train" / lbl.name)
            shutil.copy(lbl, output_dir / "labels" / "val" / lbl.name)

    # Unifies labels for the 4 classes
    for split in ["train", "val"]:
        unify_behavior_labels(output_dir / "labels" / split)

    # Generates data.yaml
    config = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(NEW_CLASSES)},
    }
    with open(yaml_path, "w") as f:
        yaml.dump(config, f)
    print(f"Behavior dataset created at {output_dir}")


def train_behavior_model(name: str, dataset_root: Path, epochs: int, device: str) -> Path:
    """Trains behavior model if it does not exist."""
    expected_best = Path(f"models/{name}/train/weights/best.pt")
    if expected_best.exists():
        print(f"Behavior model {name} already exists. Skipping training.")
        return expected_best

    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} not found.")

    from ultralytics import YOLO
    model = YOLO(BASE_MODEL_BEHAVIOUR)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=IMG_SIZE,
        batch=8,
        device=device,
        project=f"models/{name}",
        name="train",
        patience=50,
        exist_ok=True,
        mosaic=1.0,
        mixup=0.3,
        copy_paste=0.2,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        shear=5.0,
        erasing=0.4,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed, but {best_pt} was not found.")
    expected_best.parent.mkdir(parents=True, exist_ok=True)
    if best_pt != expected_best:
        shutil.copy(best_pt, expected_best)
    print(f"Behavior model {name} saved to {expected_best}")
    return expected_best


def run_behaviour_pipeline(race: str, model_name: str, model_path: Path, output_dir: Path, device: str):
    """Runs tracking + behavior on a video."""
    video = str(VIDEOS[race])
    out_dir = output_dir / "behaviour" / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Behavior tracking ({model_name}) for {race}...")
    process_tracking_and_behavior(
        video_path=video,
        dog_model_path=DOG_DETECTOR,
        behavior_model_path=str(model_path),
        output_dir=str(out_dir),
        tracker_config="./trackers/fasttrack_best.yaml",
        tracker_name="FastTrackerBEST",
        conf_track=0.25,
        conf_behavior=0.25,
        iou_threshold=0.30,
        img_size=IMG_SIZE,
        device=device,
    )
    print(f"Completed {race} ({model_name})")


def main():
    parser = argparse.ArgumentParser(description="Multirace behavior analysis")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    races = list(DATASETS_ORIG.keys())

    # --- Behavior baselines (Stanford + one breed) ---
    baseline_models = {}
    for race in races:
        dataset_dir = Path(f"datasets/behavior_baseline_{race}")
        if not args.skip_training:
            prepare_behavior_dataset(dataset_dir, [race])
        model_path = train_behavior_model(f"behavior_baseline_{race}", dataset_dir, args.epochs, args.device)
        baseline_models[race] = model_path

    # --- Multirace (Stanford + all) ---
    dataset_multi = Path("datasets/behavior_multirace")
    if not args.skip_training:
        prepare_behavior_dataset(dataset_multi, races)
    multi_model = train_behavior_model("behavior_multirace", dataset_multi, args.epochs, args.device)

    # --- Leave-One-Out (Stanford + two breeds) ---
    loo_models = {}
    for held_out in races:
        train_races = [r for r in races if r != held_out]
        dataset_name = f"behavior_loo_no_{held_out}"
        dataset_dir = Path(f"datasets/{dataset_name}")
        if not args.skip_training:
            prepare_behavior_dataset(dataset_dir, train_races)
        model_path = train_behavior_model(dataset_name, dataset_dir, args.epochs, args.device)
        loo_models[held_out] = model_path

    # --- Run behavior tracking for each combination ---
    for race in races:
        out_base = Path(f"outputs/multirace_analysis/{race}")

        # Baseline
        run_behaviour_pipeline(race, f"baseline_{race}", baseline_models[race], out_base, args.device)

        # Multirace
        run_behaviour_pipeline(race, "multirace", multi_model, out_base, args.device)

        # Leave-One-Out
        run_behaviour_pipeline(race, f"leave_one_out", loo_models[race], out_base, args.device)

    print("\nBehavior analysis completed.")

if __name__ == "__main__":
    main()