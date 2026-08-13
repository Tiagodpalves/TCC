# tracking_analysis/tuning/fasttrack.py
"""FastTracker tuning functions: single and combined."""

import json
import tempfile
import pandas as pd
import yaml
from pathlib import Path
from tracking_analysis.pipelines.tracker_comparison import run_all_trackers
from tracking_analysis.config import IMG_SIZE

BASE_CONFIG = {
    "tracker_type": "fasttrack",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "track_buffer": 30,
    "match_thresh": 0.8,
    "fuse_score": True,
    "reset_velocity_offset_occ": 5,
    "reset_pos_offset_occ": 3,
    "enlarge_bbox_occ": 1.1,
    "dampen_motion_occ": 0.5,
    "active_occ_to_lost_thresh": 10,
    "occ_cover_thresh": 0.7,
    "occ_reappear_window": 40,
    "init_iou_suppress": 0.7,
}

SINGLE_PARAM_VARIATIONS = {
    "track_high_thresh": [0.1, 0.25, 0.4],
    "new_track_thresh": [0.1, 0.25, 0.4, 0.5, 0.6],
    "match_thresh": [0.5, 0.7, 0.8, 0.9],
    "track_buffer": [10, 30, 60, 90, 120],
    "init_iou_suppress": [0.5, 0.7, 0.85, 1.0],
}


def _generate_yaml(param_name, param_value):
    config = BASE_CONFIG.copy()
    config[param_name] = param_value
    safe_val = str(param_value).replace(".", "p")
    filename = f"fasttrack_{param_name}_{safe_val}.yaml"
    return yaml.dump(config, default_flow_style=False), filename


def run_single_tuning(video_path, model_path, output_dir, conf, expected_dogs, device):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir = output_dir / "yamls"
    yaml_dir.mkdir(exist_ok=True)
    all_summaries = []
    for param_name, values in SINGLE_PARAM_VARIATIONS.items():
        for val in values:
            label = f"single_{param_name}_{str(val).replace('.', 'p')}"
            yaml_str, yaml_filename = _generate_yaml(param_name, val)
            yaml_path = yaml_dir / yaml_filename
            with open(yaml_path, "w") as f:
                f.write(yaml_str)
            out_subdir = output_dir / label
            out_subdir.mkdir(parents=True, exist_ok=True)
            print(f"Testing: {param_name} = {val}")
            try:
                df_all, df_summary, _, _, _, _ = run_all_trackers(
                    video_path, model_path, {label: str(yaml_path)}, out_subdir, conf, IMG_SIZE, expected_dogs, False, device)
                if not df_summary.empty:
                    df_summary["varied_param"] = param_name
                    df_summary["varied_value"] = val
                    all_summaries.append(df_summary)
                    print(f"  IDs={df_summary['unique_track_ids'].values[0]}, Frag={df_summary['fragmentation_index'].values[0]:.2f}")
            except Exception as e:
                print(f"  Error: {e}")
    if all_summaries:
        final_df = pd.concat(all_summaries, ignore_index=True)
        final_df.to_csv(output_dir / "single_tuning_summary.csv", index=False)
        print(f"Summary saved to {output_dir / 'single_tuning_summary.csv'}")


def run_combined_tuning(video_path, model_path, output_dir, conf, expected_dogs, device, combos_json):
    with open(combos_json, "r") as f:
        combos = json.load(f)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir = output_dir / "yamls"
    yaml_dir.mkdir(exist_ok=True)
    all_summaries = []
    for i, combo in enumerate(combos):
        config = BASE_CONFIG.copy()
        config.update(combo)
        label = f"combo_{i+1}"
        parts = [f"{k}={str(v).replace('.', 'p')}" for k, v in combo.items()]
        yaml_filename = "fasttrack_" + "_".join(parts) + ".yaml"
        yaml_str = yaml.dump(config, default_flow_style=False)
        yaml_path = yaml_dir / yaml_filename
        with open(yaml_path, "w") as f:
            f.write(yaml_str)
        out_subdir = output_dir / label
        out_subdir.mkdir(parents=True, exist_ok=True)
        print(f"Testing combo {i+1}: {combo}")
        try:
            df_all, df_summary, _, _, _, _ = run_all_trackers(
                video_path, model_path, {label: str(yaml_path)}, out_subdir, conf, IMG_SIZE, expected_dogs, False, device)
            if not df_summary.empty:
                for k, v in combo.items():
                    df_summary[f"param_{k}"] = v
                all_summaries.append(df_summary)
                print(f"  IDs={df_summary['unique_track_ids'].values[0]}, Frag={df_summary['fragmentation_index'].values[0]:.2f}")
        except Exception as e:
            print(f"  Error: {e}")
    if all_summaries:
        final_df = pd.concat(all_summaries, ignore_index=True)
        final_df.to_csv(output_dir / "combined_tuning_summary.csv", index=False)
        print(f"Summary saved to {output_dir / 'combined_tuning_summary.csv'}")