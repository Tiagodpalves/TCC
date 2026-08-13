#!/usr/bin/env python3
"""
Script to generate all behavior analysis plots from a CSV.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking_analysis.visualization.behaviour_plots import generate_all_behavior_graphs


def main():
    parser = argparse.ArgumentParser(
        description="Generates behavior plots from the timeline."
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to timeline CSV (e.g. outputs/behavior_tracking/FastTracker_behavior_timeline.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/behavior_graphs",
        help="Output directory for plots.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second of video (to convert frame to time).",
    )
    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable behavior smoothing.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=15,
        help="Window size for smoothing (moving mode).",
    )
    args = parser.parse_args()

    generate_all_behavior_graphs(
        data_path=args.data,
        output_dir=args.output,
        fps=args.fps,
        use_smooth_behavior=not args.no_smooth,
        smooth_window=args.smooth_window,
    )


if __name__ == "__main__":
    main()