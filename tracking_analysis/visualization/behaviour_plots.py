# tracking_analysis/visualization/behaviour_plots.py
"""
Behavior analysis plots from the timeline.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tracking_analysis.utils.io import load_behavior_timeline


def smooth_behavior_sequence(values, window=15):
    """Smooths behavior using moving mode in a rolling window to reduce flickering."""
    values = list(values)
    smoothed = []
    half = window // 2
    for i in range(len(values)):
        start = max(0, i - half)
        end = min(len(values), i + half + 1)
        mode_value = pd.Series(values[start:end]).mode()
        smoothed.append(mode_value.iloc[0] if len(mode_value) > 0 else values[i])
    return smoothed


def prepare_summaries_and_segments(df, fps, output_dir):
    """Generates and saves behavioral summaries and time segments."""
    summary = (
        df.groupby(["track_id", "behavior_plot"])
        .agg(
            frames=("frame", "count"),
            mean_confidence=("behavior_confidence", "mean"),
            median_confidence=("behavior_confidence", "median"),
        )
        .reset_index()
    )
    summary["seconds"] = summary["frames"] / fps
    summary = summary.rename(columns={"behavior_plot": "behavior"})
    summary.to_csv(output_dir / "behavior_summary_by_track.csv", index=False)

    df["previous_track"] = df["track_id"].shift()
    df["previous_behavior"] = df["behavior_plot"].shift()
    df["new_segment"] = (df["track_id"] != df["previous_track"]) | (
        df["behavior_plot"] != df["previous_behavior"]
    )
    df["segment_id"] = df["new_segment"].cumsum()

    segments = (
        df.groupby(["track_id", "segment_id"])
        .agg(
            start_frame=("frame", "min"),
            end_frame=("frame", "max"),
            start_time=("time", "min"),
            end_time=("time", "max"),
            behavior=("behavior_plot", "first"),
            frames=("frame", "count"),
            mean_confidence=("behavior_confidence", "mean"),
        )
        .reset_index()
    )
    segments["duration"] = segments["end_time"] - segments["start_time"] + (1 / fps)
    segments.to_csv(output_dir / "behavior_segments.csv", index=False)

    return summary, segments


# PLOTTING FUNCTIONS

def plot_timeline_by_dog(segments, track_ids, behavior_colors, behaviors, output_dir):
    fig, ax = plt.subplots(figsize=(16, max(6, len(track_ids) * 0.6)))
    y_positions = {t_id: i for i, t_id in enumerate(track_ids)}
    for _, row in segments.iterrows():
        ax.broken_barh(
            [(row["start_time"], row["duration"])],
            (y_positions[row["track_id"]] - 0.35, 0.7),
            facecolors=behavior_colors[row["behavior"]],
        )
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels([f"Dog ID {t_id}" for t_id in track_ids])
    ax.set_xlabel("Time (s)")
    ax.set_title("Behavioral timeline by dog")
    handles = [plt.Rectangle((0, 0), 1, 1, color=behavior_colors[b]) for b in behaviors]
    ax.legend(handles, behaviors, title="Behavior", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "01_behavior_timeline_by_dog.png", dpi=300)
    plt.close()


def plot_stacked_bar(summary, behaviors, behavior_colors, output_dir):
    pivot = summary.pivot_table(
        index="track_id", columns="behavior", values="seconds", aggfunc="sum", fill_value=0
    )
    pivot = pivot.reindex(columns=behaviors, fill_value=0)
    fig, ax = plt.subplots(figsize=(14, 7))
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot.index))
    for behavior in behaviors:
        values = pivot[behavior].values
        ax.bar(x, values, bottom=bottom, label=behavior, color=behavior_colors[behavior])
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels([f"Dog ID {idx}" for idx in pivot.index], rotation=45)
    ax.set_ylabel("Accumulated time (s)")
    ax.set_title("Time spent in each behavior by dog")
    ax.legend(title="Behavior", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "02_behavior_time_stacked_by_dog.png", dpi=300)
    plt.close()


def plot_overall_distribution(df, fps, behavior_colors, output_dir):
    overall = (
        df.groupby("behavior_plot")
        .agg(frames=("frame", "count"))
        .reset_index()
        .rename(columns={"behavior_plot": "behavior"})
    )
    overall["seconds"] = overall["frames"] / fps
    overall = overall.sort_values("seconds", ascending=False)
    overall.to_csv(output_dir / "overall_behavior_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(overall["behavior"], overall["seconds"], color=[behavior_colors[b] for b in overall["behavior"]])
    ax.set_ylabel("Accumulated time (s)")
    ax.set_title("Overall behavior distribution")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(output_dir / "03_overall_behavior_distribution.png", dpi=300)
    plt.close()


def plot_behavior_count_over_time(df, behaviors, behavior_colors, output_dir):
    df["time_bin"] = df["time"].astype(int)
    behavior_over_time = (
        df.groupby(["time_bin", "behavior_plot"])["track_id"]
        .nunique()
        .reset_index(name="dogs")
        .rename(columns={"behavior_plot": "behavior"})
    )
    pivot_time = behavior_over_time.pivot_table(
        index="time_bin", columns="behavior", values="dogs", fill_value=0
    )
    pivot_time = pivot_time.reindex(columns=behaviors, fill_value=0)
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.stackplot(
        pivot_time.index,
        [pivot_time[behavior].values for behavior in behaviors],
        labels=behaviors,
        colors=[behavior_colors[behavior] for behavior in behaviors],
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Number of dogs")
    ax.set_title("Number of dogs per behavior over time")
    ax.legend(title="Behavior", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "04_behavior_count_over_time.png", dpi=300)
    plt.close()


def plot_trajectories(df, track_ids, output_dir):
    if not {"center_x", "center_y"}.issubset(df.columns):
        return
    fig, ax = plt.subplots(figsize=(10, 8))
    for track_id in track_ids:
        df_track = df[df["track_id"] == track_id]
        ax.plot(df_track["center_x"], df_track["center_y"], linewidth=2, label=f"Dog ID {track_id}")
        ax.scatter(df_track["center_x"].iloc[0], df_track["center_y"].iloc[0], s=50, marker="o")
        ax.scatter(df_track["center_x"].iloc[-1], df_track["center_y"].iloc[-1], s=70, marker="x")
    ax.invert_yaxis()
    ax.set_xlabel("Center X")
    ax.set_ylabel("Center Y")
    ax.set_title("Dog trajectory by bounding box center")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "05_trajectory_by_dog.png", dpi=300)
    plt.close()


def plot_trajectories_colored(df, track_ids, behaviors, behavior_colors, output_dir):
    if not {"center_x", "center_y"}.issubset(df.columns):
        return
    for track_id in track_ids:
        df_track = df[df["track_id"] == track_id]
        fig, ax = plt.subplots(figsize=(9, 8))
        for behavior in behaviors:
            df_behavior = df_track[df_track["behavior_plot"] == behavior]
            if not df_behavior.empty:
                ax.scatter(
                    df_behavior["center_x"], df_behavior["center_y"], s=12,
                    color=behavior_colors[behavior], label=behavior, alpha=0.8,
                )
        ax.invert_yaxis()
        ax.set_xlabel("Center X")
        ax.set_ylabel("Center Y")
        ax.set_title(f"Trajectory colored by behavior — Dog ID {track_id}")
        ax.legend(title="Behavior", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(output_dir / f"06_trajectory_behavior_dog_{track_id}.png", dpi=300)
        plt.close()


def plot_confidence_boxplot(df, behaviors, output_dir):
    df_conf = df.dropna(subset=["behavior_confidence"])
    if df_conf.empty:
        return
    data = [df_conf[df_conf["behavior_plot"] == behavior]["behavior_confidence"] for behavior in behaviors]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(data, label=behaviors, showfliers=False)
    ax.set_ylabel("Behavior confidence")
    ax.set_title("Confidence distribution by behavior")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(output_dir / "07_behavior_confidence_boxplot.png", dpi=300)
    plt.close()


def plot_transition_matrix(df, behaviors, output_dir):
    transition_rows = []
    for track_id, group in df.groupby("track_id"):
        behaviors_seq = group.sort_values("frame")["behavior_plot"].tolist()
        for prev_b, next_b in zip(behaviors_seq[:-1], behaviors_seq[1:]):
            if prev_b != next_b:
                transition_rows.append({"track_id": track_id, "from_behavior": prev_b, "to_behavior": next_b})

    transitions = pd.DataFrame(transition_rows)
    if transitions.empty:
        return
    transition_counts = transitions.groupby(["from_behavior", "to_behavior"]).size().reset_index(name="count")
    transition_counts.to_csv(output_dir / "behavior_transitions.csv", index=False)

    matrix = transition_counts.pivot_table(index="from_behavior", columns="to_behavior", values="count", fill_value=0)
    matrix = matrix.reindex(index=behaviors, columns=behaviors, fill_value=0)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(matrix.values)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel("Next behavior")
    ax.set_ylabel("Previous behavior")
    ax.set_title("Transition matrix between behaviors")
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = int(matrix.values[i, j])
            if value > 0:
                ax.text(j, i, str(value), ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Number of transitions")
    plt.tight_layout()
    plt.savefig(output_dir / "08_behavior_transition_matrix.png", dpi=300)
    plt.close()


# GENERAL ORCHESTRATION

def generate_all_behavior_graphs(
    data_path: str,
    output_dir: str,
    fps: int = 30,
    use_smooth_behavior: bool = True,
    smooth_window: int = 15,
) -> None:
    """Main function that orchestrates the entire analysis and plotting workflow."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_behavior_timeline(data_path, fps)
    track_ids = sorted(df["track_id"].unique())
    print("Found tracks:", track_ids)
    print("Found raw behaviors:", sorted(df["behavior"].unique()))

    if use_smooth_behavior:
        df["behavior_plot"] = df.groupby("track_id")["behavior"].transform(
            lambda s: smooth_behavior_sequence(s, smooth_window)
        )
    else:
        df["behavior_plot"] = df["behavior"]

    behaviors = sorted(df["behavior_plot"].unique())
    cmap = plt.get_cmap("tab10")
    behavior_colors = {behavior: cmap(i % 10) for i, behavior in enumerate(behaviors)}

    summary, segments = prepare_summaries_and_segments(df, fps, out_dir)
    print("Summary by dog and behavior saved.")

    print("Generating plots...")
    plot_timeline_by_dog(segments, track_ids, behavior_colors, behaviors, out_dir)
    plot_stacked_bar(summary, behaviors, behavior_colors, out_dir)
    plot_overall_distribution(df, fps, behavior_colors, out_dir)
    plot_behavior_count_over_time(df, behaviors, behavior_colors, out_dir)
    plot_trajectories(df, track_ids, out_dir)
    plot_trajectories_colored(df, track_ids, behaviors, behavior_colors, out_dir)
    plot_confidence_boxplot(df, behaviors, out_dir)
    plot_transition_matrix(df, behaviors, out_dir)

    print(f"\nAll behavior plots saved to: {out_dir.resolve()}")