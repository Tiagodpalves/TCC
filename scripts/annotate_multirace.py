#!/usr/bin/env python3
"""
Annotates videos with tracks from each multirace model for visual inspection.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from tracking_analysis.postprocessing.annotate import annotate_video_from_csv

# Video and breed mapping
VIDEOS = {
    "labrador": Path("../Data/raw/first_puppies_labrador.mp4"),
    "cavalier": Path("../Data/raw/second_puppies_cavalier.mp4"),
    "bulldog": Path("../Data/raw/third_puppies_bulldog.mp4"),
}

MODELS = ["baseline", "multirace", "leave_one_out"]
BASE_OUTPUT = Path("outputs/multirace_analysis")


def main():
    parser = argparse.ArgumentParser(description="Annotates videos for visual analysis of multirace trackers")
    parser.add_argument("--device", type=str, default="cpu", help="Device (does not affect annotation, kept for compatibility)")
    args = parser.parse_args()

    for race, video_path in VIDEOS.items():
        if not video_path.exists():
            print(f"Video {video_path} not found. Skipping breed {race}.")
            continue

        for model_name in MODELS:
            # Path to the tracker frame-level CSV
            tracker_dir = BASE_OUTPUT / race / model_name / "tracking" / "FastTracker-BEST"
            tracker_csv = tracker_dir / "FastTracker-BEST_frame_level.csv"

            if not tracker_csv.exists():
                print(f"CSV not found: {tracker_csv}. Skipping {race}/{model_name}.")
                continue

            # Output directory for the annotated video
            output_dir = BASE_OUTPUT / race / model_name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_video = output_dir / "annotated_video.mp4"

            print(f"Annotating {race}/{model_name}...")
            annotate_video_from_csv(
                original_video_path=str(video_path),
                csv_path=str(tracker_csv),
                output_video_path=str(output_video),
                max_trail_length=60,
            )

    print("Annotation completed.")


if __name__ == "__main__":
    main()