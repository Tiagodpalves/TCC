# tracking_analysis/postprocessing/annotate.py
"""Annotates video from frame-level CSV."""

import cv2
import pandas as pd
from collections import defaultdict, deque
from pathlib import Path
from tracking_analysis.utils.viz import color_from_id, draw_label, draw_header
from tracking_analysis.utils.io import get_video_info


def annotate_video_from_csv(
    original_video_path: str,
    csv_path: str,
    output_video_path: str,
    max_trail_length: int = 60,
):
    df = pd.read_csv(csv_path)
    required = {"frame", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    df = df.sort_values(["frame", "track_id"])

    cap = cv2.VideoCapture(str(original_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {original_video_path}")

    fps, _ = get_video_info(original_video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    trails = defaultdict(lambda: deque(maxlen=max_trail_length))
    detections_by_frame = df.groupby("frame")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in detections_by_frame.groups:
            df_frame = detections_by_frame.get_group(frame_idx)
            active_ids = 0
            for _, row in df_frame.iterrows():
                track_id = int(row["track_id"])
                x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
                cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                color = color_from_id(track_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                trails[track_id].append((cx, cy))
                points = list(trails[track_id])
                for i in range(1, len(points)):
                    cv2.line(frame, points[i-1], points[i], color, 2)
                cv2.circle(frame, (cx, cy), 4, color, -1)
                label = f"ID {track_id}"
                if "behavior" in df_frame.columns and pd.notna(row.get("behavior")):
                    label += f" | {row['behavior']}"
                draw_label(frame, label, x1, y1, color)
                active_ids += 1
            draw_header(frame, "Forced IDs", frame_idx, active_ids)
        else:
            draw_header(frame, "Forced IDs", frame_idx, 0)
        out.write(frame)
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Frame {frame_idx}/{total_frames}")
    cap.release()
    out.release()
    print(f"Annotated video saved to: {output_video_path}")