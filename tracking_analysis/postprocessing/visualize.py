# tracking_analysis/postprocessing/visualize.py
"""Dedicated visualizations for the CSV with forced identities."""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from tracking_analysis.visualization.behaviour_plots import generate_all_behavior_graphs


def plot_dogs_per_frame_comparison(
    original_csv: Path = None,
    forced_csv: Path = None,
    output_dir: Path = None,
    fps: int = 30,
):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    if original_csv and Path(original_csv).exists():
        df_orig = pd.read_csv(original_csv)
        dogs_per_frame_orig = df_orig.groupby("frame")["track_id"].nunique()
        axes[0].plot(dogs_per_frame_orig.index, dogs_per_frame_orig.values, color='steelblue', linewidth=1)
        axes[0].set_title("Original tracking – unique IDs per frame")
        axes[0].axhline(6, linestyle='--', color='red', label='Expected (6)')
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "Original CSV not provided", ha='center', va='center')
    
    if forced_csv and Path(forced_csv).exists():
        df_forced = pd.read_csv(forced_csv)
        dogs_per_frame_forced = df_forced.groupby("frame")["track_id"].nunique()
        axes[1].plot(dogs_per_frame_forced.index, dogs_per_frame_forced.values, color='seagreen', linewidth=2)
        axes[1].set_title("After forcing 6 identities")
        axes[1].axhline(6, linestyle='--', color='red', label='Expected (6)')
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "Forced CSV not provided", ha='center', va='center')
    
    plt.tight_layout()
    save_path = output_dir / "dogs_per_frame_comparison.png" if output_dir else None
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()
    if save_path:
        print(f"Comparison saved to {save_path}")


def run_forced_visualization(
    forced_csv: str,
    output_dir: str,
    original_csv: str = None,
    fps: int = 30,
    smooth_window: int = 15,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Behavior plots with forced IDs
    generate_all_behavior_graphs(
        data_path=forced_csv,
        output_dir=str(out_dir),
        fps=fps,
        use_smooth_behavior=True,
        smooth_window=smooth_window,
    )
    # Fragmentation comparison
    plot_dogs_per_frame_comparison(
        original_csv=Path(original_csv) if original_csv else None,
        forced_csv=Path(forced_csv),
        output_dir=out_dir,
        fps=fps,
    )
    print(f"Forced visualizations saved to {out_dir}")