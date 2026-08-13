# tracking_analysis/pipelines/behaviour_tracking.py
"""
Integrated pipeline: dog tracking + simultaneous behavior classification.
"""

from ultralytics import YOLO
from pathlib import Path
from collections import defaultdict, deque
import pandas as pd
import cv2
import numpy as np

from tracking_analysis.utils.io import safe_name, get_video_info
from tracking_analysis.utils.viz import (
    color_from_id,
    draw_label,
    draw_header,
    annotate_frame,
)
from tracking_analysis.utils.metrics import box_iou, match_behavior_to_track


def get_behavior_detections(result, behavior_model):
    """Extracts detections from the behavior model."""
    detections = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy_values = boxes.xyxy.cpu().numpy()
    conf_values = boxes.conf.cpu().numpy()
    cls_values = boxes.cls.cpu().numpy().astype(int)

    for box, conf, cls_id in zip(xyxy_values, conf_values, cls_values):
        detections.append({
            "box": box.tolist(),
            "class_id": int(cls_id),
            "class_name": behavior_model.names[int(cls_id)],
            "confidence": float(conf),
        })
    return detections


def process_tracking_and_behavior(
    video_path: str,
    dog_model_path: str,
    behavior_model_path: str,
    output_dir: str,
    tracker_config: str = "fasttrack.yaml",
    tracker_name: str = "FastTracker",
    conf_track: float = 0.25,
    conf_behavior: float = 0.25,
    iou_threshold: float = 0.30,
    img_size: int = 640,
    device: str | int = "cpu",
    max_trail_length: int = 60,
) -> tuple[pd.DataFrame, float, Path]:
    """Executes dual inference (tracking + behavior), annotates video, and generates timeline CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path_obj = Path(video_path)

    output_video_path = out_dir / f"{safe_name(tracker_name)}_behavior_annotated_{video_path_obj.stem}.mp4"
    output_csv_path = out_dir / f"{safe_name(tracker_name)}_behavior_timeline_{video_path_obj.stem}.csv"

    fps, _ = get_video_info(video_path)

    print(f"Loading models...")
    dog_model = YOLO(dog_model_path)
    behavior_model = YOLO(behavior_model_path)

    track_results = dog_model.track(
        source=video_path,
        tracker=tracker_config,
        conf=conf_track,
        imgsz=img_size,
        persist=False,
        stream=True,
        verbose=False,
        save=False,
        device=device,
    )
    behavior_results = behavior_model.predict(
        source=video_path,
        conf=conf_behavior,
        imgsz=img_size,
        stream=True,
        verbose=False,
        iou=iou_threshold,
        save=False,
        device=device,
    )

    writer = None
    rows = []
    trails = defaultdict(lambda: deque(maxlen=max_trail_length))

    print("Processing frames and associating behaviors via IoU...")
    for frame_idx, (track_result, behavior_result) in enumerate(zip(track_results, behavior_results)):
        frame = track_result.orig_img.copy()
        behavior_detections = get_behavior_detections(behavior_result, behavior_model)
        boxes = track_result.boxes
        active_ids = 0

        if boxes is not None and boxes.id is not None:
            xyxy_values = boxes.xyxy.cpu().numpy()
            id_values = boxes.id.cpu().numpy().astype(int)
            conf_values = boxes.conf.cpu().numpy()
            active_ids = len(set(id_values.tolist()))

            for box, track_id, track_conf in zip(xyxy_values, id_values, conf_values):
                x1, y1, x2, y2 = box.tolist()
                behavior_match = match_behavior_to_track(
                    [x1, y1, x2, y2], behavior_detections, iou_threshold
                )

                color = color_from_id(track_id)
                x1_i, y1_i, x2_i, y2_i = map(int, [x1, y1, x2, y2])

                cv2.rectangle(frame, (x1_i, y1_i), (x2_i, y2_i), color, 2)
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                trails[track_id].append((cx, cy))
                points = list(trails[track_id])
                for i in range(1, len(points)):
                    cv2.line(frame, points[i - 1], points[i], color, 2)
                cv2.circle(frame, (cx, cy), 4, color, -1)

                label = f"ID {track_id} | {behavior_match['behavior']} ({behavior_match['behavior_confidence']:.2f})"
                draw_label(frame, label, x1_i, y1_i, color)

                rows.append({
                    "frame": frame_idx,
                    "time": frame_idx / fps,
                    "track_id": int(track_id),
                    "tracker": tracker_name,
                    "track_confidence": float(track_conf),
                    "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                    "center_x": float(cx), "center_y": float(cy),
                    "behavior": behavior_match["behavior"],
                    "behavior_confidence": float(behavior_match["behavior_confidence"]),
                    "behavior_iou": float(behavior_match["behavior_iou"]),
                })

        extra = f"Behaviors: {len(behavior_detections)}"
        draw_header(frame, tracker_name, frame_idx, active_ids, extra)

        if writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        writer.write(frame)

    if writer is not None:
        writer.release()

    df_timeline = pd.DataFrame(rows)
    df_timeline.to_csv(output_csv_path, index=False)

    print(f"✅ Timeline saved to: {output_csv_path}")
    print(f"✅ Annotated video saved to: {output_video_path}")

    return df_timeline, fps, out_dir


def generate_behavior_summary(df_timeline: pd.DataFrame, fps: float, output_dir: Path) -> None:
    """Groups timeline data for statistical summary by ID and behavior."""
    if df_timeline.empty:
        print("[WARNING] Empty timeline.")
        return

    summary = (
        df_timeline.groupby(["track_id", "behavior"])
        .agg(frames=("frame", "count"), mean_confidence=("behavior_confidence", "mean"))
        .reset_index()
    )
    summary["seconds"] = summary["frames"] / fps
    summary = summary.sort_values(["track_id", "frames"], ascending=[True, False])

    summary_path = output_dir / "behavior_summary_by_track.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Behavior summary saved to: {summary_path}")