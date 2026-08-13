#!/usr/bin/env python3
"""
Script to run tracker comparison.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking_analysis.config import TRACKERS, TOP_TRACKERS, BEST_TRACKER, IMG_SIZE, EXPECTED_DOGS
from tracking_analysis.pipelines.tracker_comparison import run_tracker_comparison


def main():
    parser = argparse.ArgumentParser(
        description="Tracker comparison on a video."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt",
        help="Path to YOLO detection model.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/tracker_comparison",
        help="Output directory.",
    )

    parser.add_argument(
        "--trackers",
        type=str,
        default="TOP",
        choices=["ALL", "TOP", "BEST"],
        help=(
            "Tracker group to execute: "
            "ALL (all trackers), "
            "TOP (FastTracker, ByteTrack, and BoT-SORT), or "
            "BEST (tracker configured as best)."
        ),
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Confidence threshold for detection.",
    )
    parser.add_argument(
        "--expected-dogs",
        type=int,
        default=EXPECTED_DOGS,
        help="Expected number of dogs in the video.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default='0',
        help="Device (0 for GPU, cpu for CPU).",
    )

    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Show plots interactively.",
    )
    args = parser.parse_args()

    TRACKER_GROUPS = {
        "ALL": TRACKERS,
        "TOP": TOP_TRACKERS,
        "BEST": BEST_TRACKER,
    }

    trackers = TRACKER_GROUPS[args.trackers]

    run_tracker_comparison(
        video_path=args.video,
        model_path=args.model,
        trackers=trackers,
        output_dir=args.output,
        conf=args.conf,
        expected_dogs=args.expected_dogs,
        device=args.device,
        show_plots=args.show_plots,
    )


if __name__ == "__main__":
    main()