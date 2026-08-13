#!/usr/bin/env python3
"""
Script to execute detection model comparison (grid search conf x IoU).
"""

# python scripts/run_model_comparison.py --video ../Data/raw/puppy_cam_short.mp4 --output ./outputs/second_breed/model_comparison --device 0

import argparse
import sys
from pathlib import Path

# Ensure tracking_analysis package is found
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking_analysis.pipelines.detection_comparison import run_detection_comparison


def main():
    parser = argparse.ArgumentParser(
        description="Detection model comparison via grid search (conf x IoU)."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/model_comparison_grid",
        help="Output directory for CSVs and plots (default: outputs/model_comparison_grid).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Device (0 for GPU, cpu for CPU).",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Show plots interactively.",
    )
    parser.add_argument(
        "--use_best_config",
        action="store_true",
        help="Instead of comparing, runs a single time using the best thresh and iou config.",
    )
    args = parser.parse_args()

    run_detection_comparison(
        video_path=args.video,
        output_dir=args.output,
        device=args.device,
        show_plots=args.show_plots,
        best_conf = args.use_best_config,
    )


if __name__ == "__main__":
    main()