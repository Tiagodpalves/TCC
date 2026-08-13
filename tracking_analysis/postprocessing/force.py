# tracking_analysis/postprocessing/force.py
"""
Forces exactly N identities from the tracker's tracklets,
using global tracklet association with cardinality constraint.
Offers two methods: greedy (default) and minimum-cost flow (Zhang et al., 2008).
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict


def load_tracker_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"frame", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    df["frame"] = df["frame"].astype(int)
    df["track_id"] = df["track_id"].astype(int)
    if "center_x" not in df.columns:
        df["center_x"] = (df["x1"] + df["x2"]) / 2
    if "center_y" not in df.columns:
        df["center_y"] = (df["y1"] + df["y2"]) / 2
    return df


def build_tracklets(df: pd.DataFrame) -> pd.DataFrame:
    tracklets = df.groupby("track_id").agg(
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        duration=("frame", "count"),
        avg_confidence=("track_confidence", "mean") if "track_confidence" in df.columns else ("confidence", "mean"),
        first_center_x=("center_x", "first"),
        first_center_y=("center_y", "first"),
        last_center_x=("center_x", "last"),
        last_center_y=("center_y", "last"),
    ).reset_index()
    tracklets["first_frame"] = tracklets["first_frame"].astype(int)
    tracklets["last_frame"] = tracklets["last_frame"].astype(int)
    tracklets["duration"] = tracklets["duration"].astype(int)
    return tracklets


def compute_distance(row_i, row_j):
    dx = row_i["last_center_x"] - row_j["first_center_x"]
    dy = row_i["last_center_y"] - row_j["first_center_y"]
    return np.sqrt(dx * dx + dy * dy)


def select_disjoint_paths_forced(tracklets: pd.DataFrame, n_expected: int) -> list:
    """Original greedy heuristic."""
    tracklets = tracklets.copy()
    tracklets['tid'] = tracklets['track_id']
    tracklets = tracklets.sort_values('duration', ascending=False)
    identities = []
    occupied_frames = []

    seed_tracklets = []
    used_frames = set()
    for _, row in tracklets.iterrows():
        tid = row['tid']
        frames_t = set(range(int(row['first_frame']), int(row['last_frame']) + 1))
        if frames_t.isdisjoint(used_frames):
            seed_tracklets.append(tid)
            identities.append([tid])
            occupied_frames.append(frames_t.copy())
            used_frames.update(frames_t)
            if len(seed_tracklets) == n_expected:
                break
    if len(seed_tracklets) < n_expected:
        for _ in range(len(seed_tracklets), n_expected):
            identities.append([])
            occupied_frames.append(set())

    remaining = tracklets[~tracklets['tid'].isin(seed_tracklets)]
    for _, row in remaining.iterrows():
        tid = row['tid']
        first = int(row['first_frame'])
        last = int(row['last_frame'])
        frames_t = set(range(first, last + 1))
        best_id = None
        best_dist = float('inf')
        for idx in range(n_expected):
            if frames_t.isdisjoint(occupied_frames[idx]):
                if identities[idx]:
                    last_tid = identities[idx][-1]
                    last_row = tracklets[tracklets['tid'] == last_tid].iloc[0]
                    dist = compute_distance(last_row, row)
                else:
                    dist = 0
                if dist < best_dist:
                    best_dist = dist
                    best_id = idx
        if best_id is not None:
            identities[best_id].append(tid)
            occupied_frames[best_id].update(frames_t)

    identities = [i for i in identities if i]
    while len(identities) < n_expected:
        identities.append([])
    return identities[:n_expected]


def select_disjoint_paths_mincost(tracklets: pd.DataFrame, n_expected: int, max_distance: float = 200.0) -> list:
    """
    Selects N disjoint trajectories using minimum-cost flow.
    Optimized implementation: prioritizes long tracklets and uses dynamic spatial tolerance.
    Based on Zhang et al. (2008) / Pirsiavash et al. (2011).
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("The 'networkx' package is required. Install with: pip install networkx")

    print(f"\n[DEBUG mincost] Starting... Total unique tracklets received: {len(tracklets)}")
    
    tracklets = tracklets.copy()
    tracklets['tid'] = tracklets['track_id']
    n = len(tracklets)
    if n == 0:
        print("[DEBUG mincost] WARNING: No tracklets received! Returning empty lists.")
        return [[] for _ in range(n_expected)]

    # Dictionaries to map the DataFrame index to the original trajectory ID and vice versa
    idx_to_tid = {idx: row['tid'] for idx, row in tracklets.iterrows()}

    G = nx.DiGraph()
    source = 'S'
    sink = 'T'

    # Reward multiplier PER FRAME. 
    # Ensures the solver prefers long tracklets over multiple short ones.
    REWARD_PER_FRAME = -100000 
    
    # Node and internal edge construction
    for idx, row in tracklets.iterrows():
        node_in = f"i{idx}"
        node_out = f"o{idx}"
        
        # Cost now rewards tracklet duration
        custo_tracklet = int(row['duration']) * REWARD_PER_FRAME
        
        G.add_edge(node_in, node_out, capacity=1, weight=custo_tracklet)
        G.add_edge(source, node_in, capacity=1, weight=0)
        G.add_edge(node_out, sink, capacity=1, weight=0)

    # Transition edge construction
    arestas_transicao = 0
    for i_idx, row_i in tracklets.iterrows():
        for j_idx, row_j in tracklets.iterrows():
            if i_idx == j_idx:
                continue
            
            frame_gap = row_j['first_frame'] - row_i['last_frame']
            
            # Only makes sense to connect if tracklet J starts AFTER tracklet I ends
            if frame_gap > 0:
                # Uses your original compute_distance function
                dist = compute_distance(row_i, row_j)
                
                # Dynamic tolerance: allows up to 15 pixels of movement per gap frame
                dynamic_max_dist = max_distance + (frame_gap * 15)
                
                if dist <= dynamic_max_dist:
                    # Slightly penalize transition cost based on time and space
                    custo_transicao = int(dist * 10) + int(frame_gap * 5)
                    G.add_edge(f"o{i_idx}", f"i{j_idx}", capacity=1, weight=custo_transicao)
                    arestas_transicao += 1

    print(f"[DEBUG mincost] Graph built: {G.number_of_nodes()} nodes and {G.number_of_edges()} total edges ({arestas_transicao} transition edges).")
    
    # CRITICAL FIX: In NetworkX, NEGATIVE demand = Source (Supply), POSITIVE = Sink (Demand)
    G.nodes[source]['demand'] = -n_expected
    G.nodes[sink]['demand'] = n_expected

    try:
        print(f"[DEBUG mincost] Running nx.min_cost_flow looking for {n_expected} paths...")
        flow_dict = nx.min_cost_flow(G)
        print("[DEBUG mincost] Flow calculated successfully!")
    except nx.NetworkXUnfeasible as e:
        print(f"[DEBUG mincost] CRITICAL WARNING: Unfeasible network in NetworkX! Error: {e}")
        return [[] for _ in range(n_expected)]

    identities = []
    tracklets_usados_total = 0
    
    # FIX 2: Iterate using real DataFrame indices
    for idx in tracklets.index:
        u = source
        v = f"i{idx}"
        if flow_dict.get(u, {}).get(v, 0) > 0:
            path = []
            current_node = v  
            while current_node != sink:
                if current_node.startswith('i'):
                    tracklet_idx = int(current_node[1:]) # Takes the number after "i"
                    path.append(idx_to_tid[tracklet_idx])
                    next_node = f"o{tracklet_idx}"
                elif current_node.startswith('o'):
                    next_node = None
                    for candidate, flow_val in flow_dict.get(current_node, {}).items():
                        if flow_val > 0 and candidate.startswith('i'):
                            next_node = candidate
                            break
                    if next_node is None:
                        next_node = sink
                current_node = next_node
            if path:
                identities.append(path)
                tracklets_usados_total += len(path)
                print(f"[DEBUG mincost] Path found! Identity ID includes {len(path)} tracklets.")

    print(f"[DEBUG mincost] Finished: {len(identities)} identities generated, including {tracklets_usados_total} total tracklets.")

    # If network found fewer paths than expected, pad with empty lists
    while len(identities) < n_expected:
        identities.append([])
    
    # Ensures exactly n_expected lists are returned
    return identities[:n_expected]

def export_graph_edges(identities: list, tracklets: pd.DataFrame, output_path: str):
    """
    Exports formed paths (graph edges) to a CSV file.
    Ideal for subsequent plotting with NetworkX, Gephi, etc.
    """
    edges = []
    
    # Create a dictionary for quick access to each tracklet's info
    tracklets_dict = tracklets.set_index('track_id').to_dict('index')

    for identity_id, path in enumerate(identities, start=1):
        # If identity has only 1 tracklet or none, no edges to link
        if not path or len(path) < 2:
            continue
            
        for i in range(len(path) - 1):
            u = path[i]      # Source tracklet
            v = path[i + 1]  # Target tracklet
            
            row_u = tracklets_dict[u]
            row_v = tracklets_dict[v]
            
            # Recalculate metrics to save to CSV
            dx = row_u["last_center_x"] - row_v["first_center_x"]
            dy = row_u["last_center_y"] - row_v["first_center_y"]
            dist = np.sqrt(dx * dx + dy * dy)
            frame_gap = row_v["first_frame"] - row_u["last_frame"]
            
            edges.append({
                "identity_id": identity_id, # Which dog/object this is
                "source_track_id": u,       # Source node
                "target_track_id": v,       # Target node
                "distance": dist,           # Spatial cost
                "frame_gap": frame_gap      # Temporal cost (frames without detection)
            })
            
    df_edges = pd.DataFrame(edges)
    if not df_edges.empty:
        df_edges.to_csv(output_path, index=False)
        print(f"Path graph (edges) saved to: {output_path}")
    else:
        print("Warning: No edges were formed (each identity has at most 1 tracklet). Edges CSV was not created.")


def force_identities(input_csv: str, output_csv: str, expected_dogs: int = 6, method: str = 'greedy') -> dict:
    df = load_tracker_csv(Path(input_csv))
    print(f"\n[DEBUG force] Input CSV loaded. Total original rows: {len(df)}")
    
    tracklets = build_tracklets(df)
    print(f"[DEBUG force] build_tracklets generated {len(tracklets)} tracklets.")

    if method == 'mincost':
        print("Using minimum-cost flow method (Zhang et al., 2008)...")
        selected_paths = select_disjoint_paths_mincost(tracklets, expected_dogs)
    else:
        print("Using greedy method...")
        selected_paths = select_disjoint_paths_forced(tracklets, expected_dogs)

    edges_csv_path = Path(output_csv).parent / f"graph_edges_{method}.csv"
    export_graph_edges(selected_paths, tracklets, str(edges_csv_path))

    id_mapping = {}
    for new_id, path in enumerate(selected_paths, start=1):
        for old_id in path:
            id_mapping[old_id] = new_id

    print(f"[DEBUG force] Generated id_mapping has {len(id_mapping.keys())} tracklets to be saved.")

    mapping_path = Path(output_csv).parent / "id_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(id_mapping, f, indent=2)

    df_corrected = df.copy()
    df_corrected["corrected_id"] = df_corrected["track_id"].map(id_mapping)
    
    dropped_count = df_corrected["corrected_id"].isna().sum()
    valid_count = df_corrected["corrected_id"].notna().sum()
    print(f"[DEBUG force] After applying map: {valid_count} VALIDATED rows, {dropped_count} DISCARDED rows.")

    if dropped_count > 0:
        print(f"Warning: {dropped_count} secondary tracklet detections were filtered to keep only the {expected_dogs} main identities.")

    df_corrected = df_corrected.dropna(subset=["corrected_id"])
    
    if len(df_corrected) == 0:
        print("[DEBUG force] CRITICAL ERROR: df_corrected became EMPTY after removing NaNs! Final CSV will be generated without data.")

    df_corrected["corrected_id"] = df_corrected["corrected_id"].astype(int)
    df_out = df_corrected.drop(columns=["track_id"]).rename(columns={"corrected_id": "track_id"})

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print(f"CSV with forced identities saved to: {output_csv}")
    return id_mapping