# tracking_analysis/utils/viz.py
"""
Functions for video frame annotation: colors, labels, header, and track drawing.
"""

from collections import defaultdict, deque
import cv2
import numpy as np


def color_from_id(track_id: int) -> tuple[int, int, int]:
    """
    Generates a consistent BGR color based on the track ID.
    """
    np.random.seed(track_id + 123)
    color = np.random.randint(60, 255, size=3).tolist()
    return int(color[0]), int(color[1]), int(color[2])


def draw_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """
    Draws a filled rectangle with text (colored background, black text).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    y = max(y, th + 8)

    cv2.rectangle(
        frame,
        (x, y - th - baseline - 6),
        (x + tw + 6, y + baseline),
        color,
        -1,
    )
    cv2.putText(
        frame, text, (x + 3, y - 5), font, scale, (0, 0, 0), thickness, cv2.LINE_AA,
    )


def draw_header(
    frame: np.ndarray,
    tracker_label: str,
    frame_idx: int,
    active_ids: int,
    extra_info: str = "",
) -> None:
    """
    Draws a header with general frame information.
    """
    text = f"Tracker: {tracker_label} | Frame: {frame_idx} | Targets: {active_ids}"
    if extra_info:
        text += f" | {extra_info}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    cv2.rectangle(
        frame,
        (10, 10),
        (20 + tw, 20 + th + baseline),
        (255, 255, 255),
        -1,
    )
    cv2.putText(
        frame, text, (15, 10 + th), font, scale, (0, 0, 0), thickness, cv2.LINE_AA,
    )


def annotate_frame(
    frame: np.ndarray,
    result,                     # YOLO result (boxes, ids, etc.)
    tracker_label: str,
    frame_idx: int,
    trails: dict[int, deque],   # defaultdict(deque) for trails
    max_trail_length: int = 60,
    draw_trails: bool = True,
) -> np.ndarray:
    """
    Annotates bounding boxes, IDs, confidence, and trail on the frame.
    Returns the annotated frame.
    """
    boxes = result.boxes
    active_ids = 0

    if boxes is None or boxes.id is None:
        draw_header(frame, tracker_label, frame_idx, active_ids)
        return frame

    xyxy_values = boxes.xyxy.cpu().numpy()
    id_values = boxes.id.cpu().numpy().astype(int)
    conf_values = boxes.conf.cpu().numpy()

    active_ids = len(set(id_values.tolist()))

    for box, track_id, conf in zip(xyxy_values, id_values, conf_values):
        x1, y1, x2, y2 = box.astype(int).tolist()
        color = color_from_id(track_id)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Center and trail
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        if draw_trails:
            trails[track_id].append((cx, cy))
            points = list(trails[track_id])
            for i in range(1, len(points)):
                cv2.line(frame, points[i - 1], points[i], color, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)

        # Label with ID and confidence
        label = f"ID {track_id} | conf {conf:.2f}"
        draw_label(frame, label, x1, y1, color)

    draw_header(frame, tracker_label, frame_idx, active_ids)
    return frame