# tracking_analysis/visualization/tracker_plots.py
"""
Plots for tracker comparison.
"""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from tracking_analysis.utils.io import safe_name


def save_bar_plot(
    df_summary: pd.DataFrame,
    column: str,
    title: str,
    ylabel: str,
    filename: str,
    output_dir: Path,
    show_plots: bool = False,
    ideal_line: float | None = None,
) -> None:
    plt.figure(figsize=(12, 6))
    plt.bar(df_summary["tracker"], df_summary[column])
    if ideal_line is not None:
        plt.axhline(ideal_line, linestyle="--", label="Ideal / reference")
        plt.legend()
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()


def generate_all_plots(
    df_summary: pd.DataFrame,
    df_all: pd.DataFrame,
    df_dogs_per_frame_all: pd.DataFrame,
    df_track_stats_all: pd.DataFrame,
    output_dir: Path,
    tracker_dirs: dict,
    expected_dogs: int,
    show_plots: bool = False,
    smooth_window: int = 30,        
) -> None:
    """Generates all original tracker comparison plots."""
    if df_summary.empty:
        return

    # PLOT 1 — IDs through time (one plot per tracker)
    for tracker_label in df_summary["tracker"]:
        safe_tracker = safe_name(tracker_label)
        tracker_dir = tracker_dirs.get(tracker_label, output_dir / safe_tracker)
        df_plot = df_all[df_all["tracker"] == tracker_label]
        if not df_plot.empty:
            plt.figure(figsize=(14, 7))
            plt.scatter(df_plot["frame"], df_plot["track_id"], s=3, alpha=0.6)
            plt.title(f"Tracking IDs through time — {tracker_label}")
            plt.xlabel("Frame")
            plt.ylabel("Track ID")
            plt.tight_layout()
            plt.savefig(tracker_dir / f"{safe_tracker}_ids_through_time.png", dpi=300)
            if show_plots:
                plt.show()
            else:
                plt.close()

    # PLOT 2 — Dogs per frame comparison (SMOOTHED)
    plt.figure(figsize=(14, 6))
    for tracker_label in df_summary["tracker"]:
        df_plot = df_dogs_per_frame_all[df_dogs_per_frame_all["tracker"] == tracker_label].copy()
        if df_plot.empty:
            continue

        # Sorts by frame (guarantee)
        df_plot = df_plot.sort_values("frame")

        if smooth_window > 1:
            # Calculates centered moving average
            df_plot["dogs_smooth"] = (
                df_plot["dogs_tracked"]
                .rolling(window=smooth_window, center=True, min_periods=1)
                .mean()
            )
            y_col = "dogs_smooth"
        else:
            y_col = "dogs_tracked"

        plt.plot(df_plot["frame"], df_plot[y_col], label=tracker_label, linewidth=2, alpha=0.85)

    plt.axhline(expected_dogs, linestyle="--", color="red", label=f"Expected ({expected_dogs})")
    plt.title(f"Tracked dogs per frame by tracker (smoothed, window={smooth_window})")
    plt.xlabel("Frame")
    plt.ylabel("Dogs tracked (smoothed)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "tracked_dogs_per_frame_comparison.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    # PLOTS 3 to 10 — bar plots with metrics
    metrics = [
        ("unique_track_ids", "Unique track IDs created by tracker", "Unique IDs", "unique_ids_by_tracker.png", expected_dogs),
        ("fragmentation_index", "Fragmentation index by tracker", "Unique IDs / expected dogs", "fragmentation_index_by_tracker.png", 1),
        ("mean_track_length", "Mean track length by tracker", "Mean track length (frames)", "mean_track_length_by_tracker.png", None),
        ("median_track_length", "Median track length by tracker", "Median track length (frames)", "median_track_length_by_tracker.png", None),
        ("rate_6_or_more", "Rate of frames with 6 or more tracked dogs", "Rate", "rate_6_or_more_by_tracker.png", None),
        ("mean_abs_count_error", "Mean absolute count error by tracker", "Mean absolute error", "mean_abs_count_error_by_tracker.png", None),
        ("tracks_shorter_than_30_frames", "Tracks shorter than 30 frames by tracker", "Number of short tracks", "tracks_shorter_than_30_by_tracker.png", None),
        ("mean_confidence", "Mean confidence by tracker", "Mean confidence", "mean_confidence_by_tracker.png", None),
    ]
    for col, title, ylabel, filename, ideal in metrics:
        save_bar_plot(df_summary, col, title, ylabel, filename, output_dir, show_plots, ideal)

    # PLOT 11 — Boxplot track duration
    plt.figure(figsize=(12, 6))
    trackers_order = df_summary["tracker"].tolist()
    boxplot_data = [
        df_track_stats_all[df_track_stats_all["tracker"] == tracker]["track_duration_frames"].dropna()
        for tracker in trackers_order
    ]
    plt.boxplot(boxplot_data, label=trackers_order, showfliers=False)
    plt.title("Track duration distribution by tracker")
    plt.ylabel("Track duration (frames)")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(output_dir / "track_duration_boxplot_by_tracker.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    print(f"All tracker plots saved to: {output_dir.resolve()}")