# tracking_analysis/pipelines/video_annotator.py
"""
Generation of annotated videos for tracking visualization (without behavior).
"""

from ultralytics import YOLO
from pathlib import Path
from collections import defaultdict, deque
import cv2

from tracking_analysis.utils.io import safe_name, get_video_info
from tracking_analysis.utils.viz import annotate_frame


def generate_annotated_tracking_videos(
    video_path: str,
    model_path: str,
    output_dir: str,
    trackers_dict: dict,
    conf_threshold: float = 0.15,
    img_size: int = 640,
    device: str | int = "cpu",
    max_trail_length: int = 60,
) -> None:
    """
    Runs a YOLO model with different trackers and saves annotated videos.
    """
    video_path_obj = Path(video_path)
    output_dir_obj = Path(output_dir)
    output_dir_obj.mkdir(parents=True, exist_ok=True)

    if not video_path_obj.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return
    if not Path(model_path).exists():
        print(f"[ERROR] Model not found: {model_path}")
        return

    fps, _ = get_video_info(video_path)

    for tracker_label, tracker_config in trackers_dict.items():
        print(f"\n--- Generating video for {tracker_label} ---")
        safe_tracker = safe_name(tracker_label)
        output_video_path = output_dir_obj / f"{safe_tracker}_annotated_{video_path_obj.stem}.mp4"

        model = YOLO(model_path)
        results = model.track(
            source=str(video_path),
            tracker=tracker_config,
            conf=conf_threshold,
            imgsz=img_size,
            persist=False,
            stream=True,
            verbose=False,
            save=False,
            device=device,
        )

        writer = None
        trails = defaultdict(lambda: deque(maxlen=max_trail_length))
        frame_count = 0

        for frame_idx, result in enumerate(results):
            frame = result.orig_img.copy()
            annotated = annotate_frame(frame, result, tracker_label, frame_idx, trails, max_trail_length, draw_trails=True)

            if writer is None:
                height, width = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

            writer.write(annotated)
            frame_count += 1

        if writer is not None:
            writer.release()

        print(f"Video saved to: {output_video_path} ({frame_count} frames)")

    print(f"\nVideos saved to: {output_dir_obj.resolve()}")