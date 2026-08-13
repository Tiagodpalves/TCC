#!/usr/bin/env python3
"""
Script to train the dog detector with filtered COCO.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking_analysis.pipelines.train_dog_detector import train_dog_detector


def main():
    parser = argparse.ArgumentParser(description="Train dog detector")
    parser.add_argument("--base-model", default="yolo26s.pt",
                        help="Base pre-trained model (e.g. yolo26s.pt)")
    parser.add_argument("--dataset-root", default="datasets/coco-dog",
                        help="Root directory of filtered COCO dataset (contains images/ and labels/)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0",
                        help="'cpu' or '0' for GPU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--save-period", type=int, default=10)
    parser.add_argument("--project", default="models/dog_detector")
    parser.add_argument("--name", default="train")
    args = parser.parse_args()

    train_dog_detector(
        base_model=args.base_model,
        dataset_root=args.dataset_root,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        save_period=args.save_period,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()