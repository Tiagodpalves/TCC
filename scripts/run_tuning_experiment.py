#!/usr/bin/env python3
"""
Unified script for FastTracker tuning (single and combined).
Usage examples:
  python scripts/run_tuning_experiment.py single --video ../Data/raw/puppy_cam_short.mp4 --expected-dogs 6 --device cpu
  python scripts/run_tuning_experiment.py combined --video ../Data/raw/puppy_cam_short.mp4 --expected-dogs 6 --device cpu --combos-json best_combos.json
"""

import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from tracking_analysis.tuning.fasttrack import run_single_tuning, run_combined_tuning

def main():
    parser = argparse.ArgumentParser(description="FastTracker tuning")
    sub = parser.add_subparsers(dest="mode", required=True)
    
    # Single subcommand
    p_single = sub.add_parser("single", help="Vary one parameter at a time")
    p_single.add_argument("--video", required=True)
    p_single.add_argument("--model", default="./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt")
    p_single.add_argument("--output", default="outputs/fasttrack_single_tuning")
    p_single.add_argument("--conf", type=float, default=0.25)
    p_single.add_argument("--expected-dogs", type=int, default=6)
    p_single.add_argument("--device", type=str, default="cpu")

    # Combined subcommand
    p_comb = sub.add_parser("combined", help="Test combinations defined in JSON")
    p_comb.add_argument("--video", required=True)
    p_comb.add_argument("--model", default="./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt")
    p_comb.add_argument("--output", default="outputs/fasttrack_combined_tuning")
    p_comb.add_argument("--conf", type=float, default=0.25)
    p_comb.add_argument("--expected-dogs", type=int, default=6)
    p_comb.add_argument("--device", type=str, default="cpu")
    p_comb.add_argument("--combos-json", required=True)

    args = parser.parse_args()

    if args.mode == "single":
        run_single_tuning(args.video, args.model, args.output, args.conf, args.expected_dogs, args.device)
    else:
        run_combined_tuning(args.video, args.model, args.output, args.conf, args.expected_dogs, args.device, args.combos_json)

if __name__ == "__main__":
    main()