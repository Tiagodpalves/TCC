#!/usr/bin/env python3
"""
Evaluation pipeline: Label Studio JSON conversion and HOTA calculation.
Usage examples:
  1. Convert JSON to MOT:
     python scripts/run_evaluation.py convert --input-json ground_truth/puppy_cam_gt.json --output-mot ground_truth/puppy_cam_gt.txt --video ../Data/raw/puppy_cam_short.mp4
  2. Calculate HOTA with visualizations:
     python scripts/run_evaluation.py hota --ground-truth ground_truth/puppy_cam_gt.txt --tracker-csv outputs/first_puppies/2_Tracker_Validation/FastTracker-BEST_frame_level.csv --output-dir outputs/hota_evaluation --video ../Data/raw/puppy_cam_short.mp4
"""

import argparse
import sys
from pathlib import Path

# Adds project root to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from tracking_analysis.evaluation.convert_ls import convert_ls_json_to_mot
from tracking_analysis.evaluation.hota import evaluate_hota


def main():
    parser = argparse.ArgumentParser(description="Evaluation: format conversion and HOTA metric")
    sub = parser.add_subparsers(dest="command", required=True)

    # Convert subcommand
    p_convert = sub.add_parser("convert", help="Convert Label Studio JSON to MOT")
    p_convert.add_argument("--input-json", required=True)
    p_convert.add_argument("--output-mot", required=True)
    p_convert.add_argument("--video", default=None)
    p_convert.add_argument("--width", type=int, default=None)
    p_convert.add_argument("--height", type=int, default=None)
    p_convert.add_argument("--task-id", type=int, default=None, help="Internal task ID in Label Studio (optional)")
    
    # Hota subcommand
    p_hota = sub.add_parser("hota", help="Calculate HOTA metrics")
    p_hota.add_argument("--ground-truth", required=True)
    p_hota.add_argument("--tracker-csv", required=True)
    p_hota.add_argument("--output-dir", default=None)
    p_hota.add_argument("--video", default=None, help="Original video to generate frame montage (optional)")

    args = parser.parse_args()

    if args.command == "convert":
        convert_ls_json_to_mot(
            Path(args.input_json),
            Path(args.output_mot),
            args.video,
            args.width,
            args.height,
            task_id=args.task_id
        )
    elif args.command == "hota":
        evaluate_hota(
            args.ground_truth,
            args.tracker_csv,
            args.output_dir,
            args.video,          # <-- new argument
        )


if __name__ == "__main__":
    main()