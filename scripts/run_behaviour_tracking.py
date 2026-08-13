#!/usr/bin/env python3
"""
Script to run integrated tracking with behavior classification.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking_analysis.pipelines.behaviour_tracking import (
    process_tracking_and_behavior,
    generate_behavior_summary,
)
from tracking_analysis.config import (
    IMG_SIZE,
    MAX_TRAIL_LENGTH,
    CONF_THRESHOLD_DETECTION,
    CONF_THRESHOLD_BEHAVIOR,
    IOU_THRESHOLD,
)


def main():
    parser = argparse.ArgumentParser(
        description="Tracking + behavior: generates annotated video and timeline CSV."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video.",
    )
    parser.add_argument(
        "--dog-model",
        type=str,
        default="./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt",
        help="Path to dog detection model.",
    )
    parser.add_argument(
        "--behavior-model",
        type=str,
        default="./models/runs_behavior/runs_behavior/dog_behavior_from_best_v1/weights/best.pt",
        help="Path to behavior classification model.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/behavior_tracking",
        help="Output directory.",
    )
    parser.add_argument(
        "--tracker-config",
        type=str,
        default="fasttrack.yaml",
        help="Tracker configuration file (YAML).",
    )
    parser.add_argument(
        "--tracker-name",
        type=str,
        default="FastTracker",
        help="Tracker name (for identification in output files).",
    )
    parser.add_argument(
        "--conf-track",
        type=float,
        default=CONF_THRESHOLD_DETECTION,
        help="Confidence threshold for dog detection.",
    )
    parser.add_argument(
        "--conf-behavior",
        type=float,
        default=CONF_THRESHOLD_BEHAVIOR,
        help="Confidence threshold for behavior classification.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=IOU_THRESHOLD,
        help="Minimum IoU to associate behavior with track.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=IMG_SIZE,
        help="Inference resolution.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device ('cpu' or 0 for GPU).",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=MAX_TRAIL_LENGTH,
        help="Length of visual trail.",
    )
    args = parser.parse_args()

    df_timeline, fps, out_dir = process_tracking_and_behavior(
        video_path=args.video,
        dog_model_path=args.dog_model,
        behavior_model_path=args.behavior_model,
        output_dir=args.output,
        tracker_config=args.tracker_config,
        tracker_name=args.tracker_name,
        conf_track=args.conf_track,
        conf_behavior=args.conf_behavior,
        iou_threshold=args.iou,
        img_size=args.img_size,
        device=args.device,
        max_trail_length=args.trail_length,
    )

    generate_behavior_summary(df_timeline, fps, out_dir)


if __name__ == "__main__":
    main()