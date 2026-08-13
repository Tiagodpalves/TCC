# tracking_analysis/visualization/model_plots.py
"""
Plots for detection model comparison (grid search).
"""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

plt.style.use("seaborn-v0_8-whitegrid")


def generate_plots(
    df_all: pd.DataFrame,
    df_summary: pd.DataFrame,
    plots_dir: Path,
    models_dict: dict,
    combinations: list[tuple[float, float]],
    expected_dogs: int = 6,
    smooth_window: int = 30,
    show_plots: bool = False,
) -> None:
    """Generates and saves all detection evaluation plots."""

    # 1. Smoothed line plots per combination (conf, iou)
    for conf, iou in combinations:
        plt.figure(figsize=(14, 6))
        df_config = df_all[(df_all["conf_threshold"] == conf) & (df_all["iou_threshold"] == iou)]
        max_detected_in_config = 0

        for model_label in models_dict.keys():
            df_plot = df_config[df_config["model"] == model_label].copy()
            if df_plot.empty:
                continue
            df_plot["smooth_dogs"] = (
                df_plot["dog_count"]
                .rolling(window=smooth_window, center=True, min_periods=1)
                .mean()
            )
            current_max = df_plot["smooth_dogs"].max()
            if pd.notna(current_max) and current_max > max_detected_in_config:
                max_detected_in_config = current_max

            plt.plot(
                df_plot["frame"],
                df_plot["smooth_dogs"],
                label=model_label,
                linewidth=2,
                alpha=0.9,
            )

        plt.axhline(
            expected_dogs, color="red", linestyle="--", linewidth=2, label=f"Ground Truth ({expected_dogs})"
        )
        plt.title(f"Detected Dogs per Frame (Smoothed) | CONF: {conf} | IOU: {iou}", pad=15)
        plt.xlabel("Frame")
        plt.ylabel(f"Moving Average of Dogs (Window={smooth_window})")
        y_max = max(expected_dogs + 2, max_detected_in_config + 1)
        plt.ylim(0, y_max)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(plots_dir / f"timeline_smooth_conf{conf}_iou{iou}.png", dpi=300)
        if show_plots:
            plt.show()
        else:
            plt.close()

    # 2. Aggregated bar plots
    plt.figure(figsize=(10, 6))
    plt.bar(df_summary["model"], df_summary["mean_dogs_per_frame"], edgecolor="black")
    plt.axhline(expected_dogs, color="red", linestyle="--", label="Expected")
    plt.title("Overall Mean Detected Dogs per Frame\n(Aggregating all configurations)", pad=15)
    plt.ylabel("Dogs per Frame")
    plt.xlabel("Model")
    plt.xticks(rotation=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "global_mean_dogs_per_frame.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    plt.figure(figsize=(10, 6))
    df_summary["rate_6_or_more_pct"] = df_summary["rate_6_or_more"] * 100
    plt.bar(df_summary["model"], df_summary["rate_6_or_more_pct"], edgecolor="black")
    plt.title("Accuracy Rate for 6 or More Dogs\n(Overall Performance)", pad=15)
    plt.ylabel("Frames (%)")
    plt.xlabel("Model")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(plots_dir / "global_frames_with_6_or_more.png", dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    print(f"All detection plots saved to: {plots_dir.resolve()}")