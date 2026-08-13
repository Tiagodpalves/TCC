#!/usr/bin/env python3
"""
Comparison of detection models (best configuration) for each breed,
using baseline, multiracial, and leave-one-out models.
Saves to outputs/multirace_analysis/<breed>/1_Model_Comparison/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from tracking_analysis.pipelines.detection_comparison import run_detection_comparison

# Trained model paths
MODEL_PATHS = {
    "baseline_labrador": "models/baseline_labrador/train/weights/best.pt",
    "baseline_cavalier": "models/baseline_cavalier/train/weights/best.pt",
    "baseline_bulldog": "models/baseline_bulldog/train/weights/best.pt",
    "multirace": "models/multirace/train/weights/best.pt",
    "loo_no_labrador": "models/loo_no_labrador/train/weights/best.pt",
    "loo_no_cavalier": "models/loo_no_cavalier/train/weights/best.pt",
    "loo_no_bulldog": "models/loo_no_bulldog/train/weights/best.pt",
}

VIDEOS = {
    "labrador": "../Data/raw/first_puppies_labrador.mp4",
    "cavalier": "../Data/raw/second_puppies_cavalier.mp4",
    "bulldog": "../Data/raw/third_puppies_bulldog.mp4",
}

# Model combinations to test for each breed
COMBINATIONS = {
    "labrador": {
        "Baseline Labrador": MODEL_PATHS["baseline_labrador"],
        "Multiracial": MODEL_PATHS["multirace"],
        "LOO without Labrador": MODEL_PATHS["loo_no_labrador"],
    },
    "cavalier": {
        "Baseline Cavalier": MODEL_PATHS["baseline_cavalier"],
        "Multiracial": MODEL_PATHS["multirace"],
        "LOO without Cavalier": MODEL_PATHS["loo_no_cavalier"],
    },
    "bulldog": {
        "Baseline Bulldog": MODEL_PATHS["baseline_bulldog"],
        "Multiracial": MODEL_PATHS["multirace"],
        "LOO without Bulldog": MODEL_PATHS["loo_no_bulldog"],
    },
}

def main():
    for race, models_dict in COMBINATIONS.items():
        video = VIDEOS[race]
        output = f"outputs/multirace_analysis/{race}/1_Model_Comparison"
        print(f"\n=== Model comparison for {race} ===")
        run_detection_comparison(
            video_path=video,
            output_dir=output,
            device=0,
            show_plots=False,
            best_conf=True,                # uses only CONF=0.25, IOU=0.30
            custom_models=models_dict,     # passes models directly
        )

if __name__ == "__main__":
    main()