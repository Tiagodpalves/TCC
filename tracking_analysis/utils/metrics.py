# tracking_analysis/utils/metrics.py
"""
Metrics and helper functions for tracking and behavior evaluation.
"""

import numpy as np
import pandas as pd

def box_iou(box_a: list[float], box_b: list[float]) -> float:
    """
    Calculates Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2].
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def match_behavior_to_track(
    track_box: list[float],
    behavior_detections: list[dict],
    iou_threshold: float = 0.3,
) -> dict:
    """
    Associates a tracking bounding box with the best behavior detection using IoU.
    Returns a dictionary with 'behavior', 'behavior_confidence', and 'behavior_iou'.
    """
    best_match = None
    best_iou = 0.0

    for det in behavior_detections:
        iou = box_iou(track_box, det["box"])
        if iou > best_iou:
            best_iou = iou
            best_match = det

    if best_match is None or best_iou < iou_threshold:
        return {
            "behavior": "unknown",
            "behavior_confidence": 0.0,
            "behavior_iou": best_iou,
        }

    return {
        "behavior": best_match["class_name"],
        "behavior_confidence": best_match["confidence"],
        "behavior_iou": best_iou,
    }


def compute_gap_metrics(df_tracker: "pd.DataFrame") -> dict:
    """
    Calculates internal gap metrics in tracks:
    - total_internal_gaps
    - mean_internal_gap
    - median_internal_gap
    - max_internal_gap
    """
    import pandas as pd  # local to avoid polluting global namespace

    gap_lengths = []
    for _, group in df_tracker.groupby("track_id"):
        frames = np.sort(group["frame"].unique())
        if len(frames) <= 1:
            continue
        diffs = np.diff(frames)
        internal_gaps = diffs[diffs > 1] - 1
        gap_lengths.extend(internal_gaps.tolist())

    if not gap_lengths:
        return {
            "total_internal_gaps": 0,
            "mean_internal_gap": 0.0,
            "median_internal_gap": 0.0,
            "max_internal_gap": 0,
        }

    return {
        "total_internal_gaps": len(gap_lengths),
        "mean_internal_gap": float(np.mean(gap_lengths)),
        "median_internal_gap": float(np.median(gap_lengths)),
        "max_internal_gap": int(np.max(gap_lengths)),
    }