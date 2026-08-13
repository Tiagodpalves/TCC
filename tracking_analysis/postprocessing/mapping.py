# tracking_analysis/postprocessing/mapping.py
"""Applies ID mapping to a behavior CSV."""

import json
import pandas as pd
from pathlib import Path


def apply_mapping_to_behavior(behavior_csv: str, mapping_json: str, output_csv: str):
    df_behavior = pd.read_csv(behavior_csv)
    with open(mapping_json, "r") as f:
        mapping = json.load(f)
    mapping = {int(float(k)): v for k, v in mapping.items()}
    df_behavior["track_id"] = df_behavior["track_id"].map(mapping)
    df_behavior = df_behavior.dropna(subset=["track_id"])
    df_behavior["track_id"] = df_behavior["track_id"].astype(int)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df_behavior.to_csv(output_csv, index=False)
    print(f"CSV with mapped behavior saved to: {output_csv}")