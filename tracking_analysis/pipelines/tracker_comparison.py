# tracking_analysis/pipelines/tracker_comparison.py
"""
Tracker comparison: executes multiple trackers, calculates metrics, and generates plots.
"""

from ultralytics import YOLO
import pandas as pd
import numpy as np
from pathlib import Path

from tracking_analysis.utils.io import safe_name, get_video_info
from tracking_analysis.utils.metrics import compute_gap_metrics
from tracking_analysis.config import IMG_SIZE, EXPECTED_DOGS
from tracking_analysis.visualization.tracker_plots import generate_all_plots


def get_class_name(names, class_id):
    """Works for both dict and list."""
    if class_id is None:
        return None
    if isinstance(names, dict):
        return names.get(class_id, str(class_id))
    if isinstance(names, list) and class_id < len(names):
        return names[class_id]
    return str(class_id)


def run_all_trackers(
    video_path: str,
    model_path: str,
    trackers: dict,
    output_dir: Path,
    conf: float = 0.15,
    img_size: int = 640,
    expected_dogs: int = 6,
    save_tracked_video: bool = True,
    device: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Executes all trackers and compiles raw and summary metrics."""
    all_rows = []
    summary_rows = []
    all_track_stats_rows = []
    all_dogs_per_frame_rows = []
    error_rows = []
    tracker_dirs = {}

    fps, video_total_frames = get_video_info(video_path)

    for tracker_label, tracker_config in trackers.items():
        safe_tracker = safe_name(tracker_label)
        tracker_dir = output_dir / safe_tracker
        tracker_dir.mkdir(parents=True, exist_ok=True)
        tracker_dirs[tracker_label] = tracker_dir

        print(f"\n{'='*70}\nRunning tracker: {tracker_label}\nConfig: {tracker_config}\n{'='*70}")

        try:
            model = YOLO(model_path)
            results = model.track(
                source=video_path,
                tracker=tracker_config,
                conf=conf,
                imgsz=img_size,
                persist=False,
                stream=True,
                verbose=False,
                save=save_tracked_video,
                project=str(tracker_dir),
                name="tracked_video",
                exist_ok=True,
                device=device,
            )

            tracker_rows = []
            for frame_idx, result in enumerate(results):
                boxes = result.boxes
                if boxes is None or boxes.id is None:
                    continue

                xyxy_values = boxes.xyxy.cpu().numpy()
                id_values = boxes.id.cpu().numpy()
                conf_values = boxes.conf.cpu().numpy()
                cls_values = boxes.cls.cpu().numpy() if boxes.cls is not None else [None] * len(xyxy_values)

                for box, track_id, b_conf, cls_id in zip(xyxy_values, id_values, conf_values, cls_values):
                    x1, y1, x2, y2 = box.tolist()
                    cls_id = int(cls_id) if cls_id is not None else None
                    cls_name = get_class_name(model.names, cls_id)

                    tracker_rows.append({
                        "tracker": tracker_label,
                        "tracker_config": tracker_config,
                        "frame": int(frame_idx),
                        "time": frame_idx / fps,
                        "track_id": int(track_id),
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "confidence": float(b_conf),
                        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                        "width": float(x2 - x1), "height": float(y2 - y1),
                        "center_x": float((x1 + x2) / 2), "center_y": float((y1 + y2) / 2),
                    })

            df_tracker = pd.DataFrame(tracker_rows)
            all_rows.extend(tracker_rows)

            if df_tracker.empty:
                error_rows.append({"tracker": tracker_label, "error": "No track generated"})
                continue

            total_frames = video_total_frames if video_total_frames is not None else int(df_tracker["frame"].max()) + 1
            full_frames = pd.DataFrame({"frame": range(total_frames)})

            dogs_per_frame = df_tracker.groupby("frame")["track_id"].nunique().reset_index(name="dogs_tracked")
            dogs_per_frame_full = full_frames.merge(dogs_per_frame, on="frame", how="left").fillna({"dogs_tracked": 0})
            dogs_per_frame_full["dogs_tracked"] = dogs_per_frame_full["dogs_tracked"].astype(int)
            dogs_per_frame_full["tracker"] = tracker_label
            dogs_per_frame_full["count_error"] = dogs_per_frame_full["dogs_tracked"] - expected_dogs
            dogs_per_frame_full["abs_count_error"] = dogs_per_frame_full["count_error"].abs()
            all_dogs_per_frame_rows.extend(dogs_per_frame_full.to_dict("records"))

            track_stats = (
                df_tracker.groupby("track_id")
                .agg(
                    start_frame=("frame", "min"),
                    end_frame=("frame", "max"),
                    detections=("frame", "count"),
                    mean_confidence=("confidence", "mean"),
                    median_confidence=("confidence", "median"),
                    std_confidence=("confidence", "std"),
                    mean_width=("width", "mean"),
                    mean_height=("height", "mean"),
                )
                .reset_index()
            )
            track_stats["tracker"] = tracker_label
            track_stats["track_duration_frames"] = track_stats["end_frame"] - track_stats["start_frame"] + 1
            track_stats["track_duration_seconds"] = track_stats["track_duration_frames"] / fps
            track_stats["coverage_ratio"] = track_stats["detections"] / track_stats["track_duration_frames"]
            all_track_stats_rows.extend(track_stats.to_dict("records"))

            gap_metrics = compute_gap_metrics(df_tracker)

            unique_ids = df_tracker["track_id"].nunique()
            total_detections = len(df_tracker)

            frames_with_detection = int((dogs_per_frame_full["dogs_tracked"] > 0).sum())
            frames_with_5 = int((dogs_per_frame_full["dogs_tracked"] >= 5).sum())
            frames_with_6 = int((dogs_per_frame_full["dogs_tracked"] >= 6).sum())
            frames_exactly_6 = int((dogs_per_frame_full["dogs_tracked"] == expected_dogs).sum())
            frames_above_6 = int((dogs_per_frame_full["dogs_tracked"] > expected_dogs).sum())
            frames_below_6 = int((dogs_per_frame_full["dogs_tracked"] < expected_dogs).sum())

            mean_dogs = dogs_per_frame_full["dogs_tracked"].mean()
            std_dogs = dogs_per_frame_full["dogs_tracked"].std()

            short_30 = int((track_stats["track_duration_frames"] < 30).sum())
            short_90 = int((track_stats["track_duration_frames"] < 90).sum())
            short_150 = int((track_stats["track_duration_frames"] < 150).sum())
            long_300 = int((track_stats["track_duration_frames"] >= 300).sum())
            long_600 = int((track_stats["track_duration_frames"] >= 600).sum())

            summary = {
                "tracker": tracker_label,
                "tracker_config": tracker_config,
                "total_frames": total_frames,
                "frames_with_detection": frames_with_detection,
                "detection_rate": frames_with_detection / total_frames,
                "total_detections": total_detections,
                "unique_track_ids": unique_ids,
                "fragmentation_index": unique_ids / expected_dogs,
                "mean_dogs_per_frame": mean_dogs,
                "median_dogs_per_frame": dogs_per_frame_full["dogs_tracked"].median(),
                "std_dogs_per_frame": std_dogs,
                "cv_dogs_per_frame": (std_dogs / mean_dogs) if mean_dogs > 0 else np.nan,
                "max_dogs_in_frame": dogs_per_frame_full["dogs_tracked"].max(),
                "frames_with_5_or_more": frames_with_5,
                "frames_with_6_or_more": frames_with_6,
                "frames_exactly_6": frames_exactly_6,
                "frames_above_6": frames_above_6,
                "frames_below_6": frames_below_6,
                "rate_5_or_more": frames_with_5 / total_frames,
                "rate_6_or_more": frames_with_6 / total_frames,
                "rate_exactly_6": frames_exactly_6 / total_frames,
                "rate_above_6": frames_above_6 / total_frames,
                "rate_below_6": frames_below_6 / total_frames,
                "mean_abs_count_error": dogs_per_frame_full["abs_count_error"].mean(),
                "rmse_count_error": np.sqrt((dogs_per_frame_full["count_error"] ** 2).mean()),
                "mean_track_length": track_stats["track_duration_frames"].mean(),
                "median_track_length": track_stats["track_duration_frames"].median(),
                "std_track_length": track_stats["track_duration_frames"].std(),
                "min_track_length": track_stats["track_duration_frames"].min(),
                "max_track_length": track_stats["track_duration_frames"].max(),
                "mean_track_seconds": track_stats["track_duration_seconds"].mean(),
                "median_track_seconds": track_stats["track_duration_seconds"].median(),
                "max_track_seconds": track_stats["track_duration_seconds"].max(),
                "tracks_shorter_than_30_frames": short_30,
                "tracks_shorter_than_90_frames": short_90,
                "tracks_shorter_than_150_frames": short_150,
                "tracks_longer_than_300_frames": long_300,
                "tracks_longer_than_600_frames": long_600,
                "rate_tracks_shorter_than_30": short_30 / unique_ids if unique_ids else 0,
                "rate_tracks_shorter_than_90": short_90 / unique_ids if unique_ids else 0,
                "rate_tracks_shorter_than_150": short_150 / unique_ids if unique_ids else 0,
                "rate_tracks_longer_than_300": long_300 / unique_ids if unique_ids else 0,
                "rate_tracks_longer_than_600": long_600 / unique_ids if unique_ids else 0,
                "mean_track_coverage": track_stats["coverage_ratio"].mean(),
                "median_track_coverage": track_stats["coverage_ratio"].median(),
                "std_track_coverage": track_stats["coverage_ratio"].std(),
                "mean_confidence": df_tracker["confidence"].mean(),
                "median_confidence": df_tracker["confidence"].median(),
                "std_confidence": df_tracker["confidence"].std(),
                "min_confidence": df_tracker["confidence"].min(),
                "max_confidence": df_tracker["confidence"].max(),
                **gap_metrics,
            }
            summary_rows.append(summary)

            df_tracker.to_csv(tracker_dir / f"{safe_tracker}_frame_level.csv", index=False)
            track_stats.to_csv(tracker_dir / f"{safe_tracker}_track_stats.csv", index=False)
            dogs_per_frame_full.to_csv(tracker_dir / f"{safe_tracker}_dogs_per_frame.csv", index=False)

            print(f"OK: {tracker_label} – IDs: {unique_ids}, Mean dogs/frame: {mean_dogs:.3f}, Frag: {summary['fragmentation_index']:.3f}")

        except Exception as e:
            print(f"[ERROR] Tracker {tracker_label} failed: {e}")
            error_rows.append({"tracker": tracker_label, "error": str(e)})

    return (
        pd.DataFrame(all_rows),
        pd.DataFrame(summary_rows),
        pd.DataFrame(all_track_stats_rows),
        pd.DataFrame(all_dogs_per_frame_rows),
        pd.DataFrame(error_rows),
        tracker_dirs,
    )


def run_tracker_comparison(
    video_path: str,
    model_path: str,
    trackers: dict,
    output_dir: str = "outputs/tracker_full_comparison",
    conf: float = 0.15,
    expected_dogs: int = 6,
    device: int = 0,
    show_plots: bool = False,
) -> None:
    """Main function that orchestrates the complete comparison."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TRACKER COMPARISON")
    print(f"Video: {video_path}")
    print(f"Model: {model_path}")
    print("=" * 70)

    df_all, df_summary, df_track_stats, df_dogs, df_errors, tracker_dirs = run_all_trackers(
        video_path=video_path,
        model_path=model_path,
        trackers=trackers,
        output_dir=out_dir,
        conf=conf,
        img_size=IMG_SIZE,
        expected_dogs=expected_dogs,
        device=device,
    )

    df_all.to_csv(out_dir / "all_trackers_frame_level.csv", index=False)
    df_summary.to_csv(out_dir / "tracker_summary.csv", index=False)
    df_track_stats.to_csv(out_dir / "all_trackers_track_stats.csv", index=False)
    df_dogs.to_csv(out_dir / "all_trackers_dogs_per_frame.csv", index=False)
    df_errors.to_csv(out_dir / "tracker_errors.csv", index=False)

    print("\n=== SUMMARY ===")
    print(df_summary if not df_summary.empty else "No valid results.")

    if not df_summary.empty:
        generate_all_plots(
            df_summary=df_summary,
            df_all=df_all,
            df_dogs_per_frame_all=df_dogs,
            df_track_stats_all=df_track_stats,
            output_dir=out_dir,
            tracker_dirs=tracker_dirs,
            expected_dogs=expected_dogs,
            show_plots=show_plots,
        )

    print(f"\nFiles saved to: {out_dir.resolve()}")