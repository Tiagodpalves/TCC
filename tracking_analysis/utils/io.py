# tracking_analysis/utils/io.py
"""
I/O utility functions: safe names, FPS extraction, data loading.
"""

import re
from pathlib import Path
import cv2
import pandas as pd
import numpy as np


def safe_name(name: str) -> str:
    """
    Removes spaces and special characters, keeping only A-Z, a-z, 0-9, _, -, and .
    Ideal for generating file and folder names.
    """
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def get_video_info(video_path: str) -> tuple[float, int | None]:
    """
    Returns (fps, total_frames) for the video.
    If fps is unreliable, defaults to 30.
    If total_frames cannot be read, returns None.
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps is None or fps <= 0 or np.isnan(fps):
        fps = 30.0
    if total_frames <= 0:
        total_frames = None

    return fps, total_frames


def load_behavior_timeline(data_path: str | Path, fps: int = 30) -> pd.DataFrame:
    """
    Loads and cleans a behavioral timeline CSV (or Excel) file.
    Expects columns: frame, track_id, behavior (and optionally time, behavior_confidence).
    """
    data_path = Path(data_path)
    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(data_path)
    else:
        raise ValueError(f"Unsupported format: {data_path.suffix}")

    required = ["frame", "track_id", "behavior"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    df["frame"] = pd.to_numeric(df["frame"], errors="coerce")
    df["track_id"] = pd.to_numeric(df["track_id"], errors="coerce")
    df["behavior"] = df["behavior"].fillna("unknown").astype(str)
    df = df.dropna(subset=["frame", "track_id"])

    df["frame"] = df["frame"].astype(int)
    df["track_id"] = df["track_id"].astype(int)

    # Time column: if it doesn't exist, calculate from frame
    if "time" not in df.columns:
        df["time"] = df["frame"] / fps
    else:
        df["time"] = pd.to_numeric(df["time"], errors="coerce").fillna(df["frame"] / fps)

    # Behavior confidence, if present
    if "behavior_confidence" not in df.columns:
        df["behavior_confidence"] = np.nan
    else:
        df["behavior_confidence"] = pd.to_numeric(df["behavior_confidence"], errors="coerce")

    # Calculates bounding box center, if possible
    if "center_x" not in df.columns and {"x1", "x2"}.issubset(df.columns):
        df["center_x"] = (df["x1"] + df["x2"]) / 2
    if "center_y" not in df.columns and {"y1", "y2"}.issubset(df.columns):
        df["center_y"] = (df["y1"] + df["y2"]) / 2

    df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
    return df