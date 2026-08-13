# tracking_analysis/evaluation/hota.py
"""HOTA evaluation using the official TrackEval library."""

import tempfile
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # to save figures without opening a window
import matplotlib.pyplot as plt

# Recreates aliases removed in numpy >= 1.24 to prevent TrackEval from breaking
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'bool'):
    np.bool = bool
    
import trackeval
from trackeval.datasets.mot_challenge_2d_box import MotChallenge2DBox
from trackeval.metrics.hota import HOTA


def convert_tracker_csv_to_mot(csv_path: Path, output_path: Path) -> None:
    """
    Converts tracker frame-level CSV (x1,y1,x2,y2) to MOT format:
    <frame>, <id>, <x>, <y>, <w>, <h>, <conf>, -1, -1, -1
    """
    df = pd.read_csv(csv_path)
    required = {"frame", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    x = df["x1"]
    y = df["y1"]
    w = df["x2"] - df["x1"]
    h = df["y2"] - df["y1"]
    conf = df.get("confidence", 1.0)

    # CORRECTION: Ensures frames start at 1 (MOT format)
    frames = df["frame"].astype(int)
    if frames.min() == 0:
        frames = frames + 1

    mot_df = pd.DataFrame({
        "frame": frames,
        "id": df["track_id"].astype(int),
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "conf": conf,
        "dummy1": -1,
        "dummy2": -1,
        "dummy3": -1,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mot_df.to_csv(output_path, index=False, header=False)


def prepare_trackeval_dataset(gt_mot_path: Path, tracker_mot_path: Path, tmp_dir: Path) -> tuple:
    """
    Creates the directory structure expected by TrackEval and the seqinfo.ini file.
    """
    seq_name = "my_sequence"
    tracker_name = "data"

    # Ground truth structure
    gt_dir = tmp_dir / "gt" / seq_name / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(gt_mot_path, gt_dir / "gt.txt")
    
    # TrackEval REQUIRES seqinfo.ini to know the sequence length
    # Infer seqLength by reading the maximum frame in Ground Truth
    gt_df = pd.read_csv(gt_mot_path, header=None)
    seq_length = int(gt_df[0].max())
    
    seqinfo = f"""[Sequence]
name={seq_name}
imDir=img1
frameRate=30
seqLength={seq_length}
imWidth=1920
imHeight=1080
imExt=.jpg
"""
    with open(gt_dir.parent / "seqinfo.ini", "w") as f:
        f.write(seqinfo)

    # Tracker structure
    tracker_dir = tmp_dir / "tracker" / tracker_name / "data"
    tracker_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(tracker_mot_path, tracker_dir / f"{seq_name}.txt")

    return str(tmp_dir), seq_name, tracker_name


def plot_metrics(metrics: dict, output_path: Path):
    """Generates bar plot with HOTA metrics."""
    names = list(metrics.keys())
    values = list(metrics.values())
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Score')
    ax.set_title('HOTA Metrics')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{v:.3f}', ha='center', va='bottom')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Metrics plot saved to: {output_path}")


def save_frame_examples(video_path: str, gt_mot_path: Path, tracker_csv_path: Path,
                        output_dir: Path, num_good=3, num_bad=3, min_distance=300):
    """
    Saves individual frames with good and bad matches between GT and tracker.
    Ensures a minimum distance (min_distance) between frames of the same type.
    """
    # Load GT and tracker
    gt = pd.read_csv(gt_mot_path, header=None, names=['frame','id','x','y','w','h','conf','class','vis'])
    trk = pd.read_csv(tracker_csv_path)
    trk['x'] = trk['x1']
    trk['y'] = trk['y1']
    trk['w'] = trk['x2'] - trk['x1']
    trk['h'] = trk['y2'] - trk['y1']

    # Calculate per-frame IoU (average of match IoUs)
    frames_iou = []
    common_frames = sorted(set(gt['frame'].unique()) & set(trk['frame'].unique()))
    for f in common_frames:
        gt_f = gt[gt['frame'] == f]
        trk_f = trk[trk['frame'] == f]
        if len(gt_f) == 0 or len(trk_f) == 0:
            continue
        ious = []
        for _, g in gt_f.iterrows():
            g_box = [g['x'], g['y'], g['x']+g['w'], g['y']+g['h']]
            best_iou = 0
            for _, t in trk_f.iterrows():
                t_box = [t['x'], t['y'], t['x']+t['w'], t['y']+t['h']]
                xi1 = max(g_box[0], t_box[0]); yi1 = max(g_box[1], t_box[1])
                xi2 = min(g_box[2], t_box[2]); yi2 = min(g_box[3], t_box[3])
                inter = max(0, xi2-xi1) * max(0, yi2-yi1)
                area_g = (g_box[2]-g_box[0]) * (g_box[3]-g_box[1])
                area_t = (t_box[2]-t_box[0]) * (t_box[3]-t_box[1])
                iou = inter / (area_g + area_t - inter + 1e-10)
                if iou > best_iou:
                    best_iou = iou
            ious.append(best_iou)
        frames_iou.append((f, np.mean(ious)))

    if not frames_iou:
        print("No common frames between GT and tracker to generate examples.")
        return

    # Sort by IoU
    frames_iou_sorted = sorted(frames_iou, key=lambda x: x[1])

    # Select bad frames (lowest IoU) and good frames (highest IoU) respecting minimum distance
    def select_spaced(candidates, n, min_dist):
        """Selects n frames from `candidates` with a minimum distance between them."""
        selected = []
        for f, iou in candidates:
            if all(abs(f - s[0]) >= min_dist for s in selected):
                selected.append((f, iou))
            if len(selected) == n:
                break
        return selected

    bad_candidates = frames_iou_sorted
    good_candidates = list(reversed(frames_iou_sorted))

    bad_frames = select_spaced(bad_candidates, num_bad, min_distance)
    good_frames = select_spaced(good_candidates, num_good, min_distance)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return

    def draw_boxes(img, df, color):
        for _, row in df.iterrows():
            x1, y1 = int(row['x']), int(row['y'])
            x2, y2 = int(row['x']+row['w']), int(row['y']+row['h'])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save bad frames
    for i, (f, iou) in enumerate(bad_frames, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ret, frame = cap.read()
        if not ret:
            continue
        gt_f = gt[gt['frame'] == f]
        trk_f = trk[trk['frame'] == f]
        draw_boxes(frame, gt_f, (0, 0, 255))     # GT red
        draw_boxes(frame, trk_f, (255, 0, 0))    # tracker blue
        cv2.putText(frame, f'Frame {f} | IoU={iou:.2f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out_path = output_dir / f"frame_bad_{i:02d}.png"
        cv2.imwrite(str(out_path), frame)
        print(f"Bad frame {i} saved: frame {f}, IoU={iou:.2f} -> {out_path}")

    # Save good frames
    for i, (f, iou) in enumerate(good_frames, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ret, frame = cap.read()
        if not ret:
            continue
        gt_f = gt[gt['frame'] == f]
        trk_f = trk[trk['frame'] == f]
        draw_boxes(frame, gt_f, (0, 0, 255))
        draw_boxes(frame, trk_f, (255, 0, 0))
        cv2.putText(frame, f'Frame {f} | IoU={iou:.2f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out_path = output_dir / f"frame_good_{i:02d}.png"
        cv2.imwrite(str(out_path), frame)
        print(f"Good frame {i} saved: frame {f}, IoU={iou:.2f} -> {out_path}")

    cap.release()

def evaluate_hota(ground_truth_path: str, tracker_csv_path: str,
                  output_dir: str = None, video_path: str = None) -> dict:
    """
    Evaluates tracking with the HOTA metric using TrackEval.
    If output_dir is provided, also generates plots and frame montage.
    """
    tracker_mot_path = Path(tracker_csv_path).with_suffix(".mot.txt")
    convert_tracker_csv_to_mot(Path(tracker_csv_path), tracker_mot_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)
        dataset_root, seq_name, tracker_name = prepare_trackeval_dataset(
            Path(ground_truth_path), tracker_mot_path, tmp_dir
        )

        dataset_config = {
            'GT_FOLDER': str(tmp_dir / 'gt'),
            'TRACKERS_FOLDER': str(tmp_dir / 'tracker'),
            'SEQ_INFO': {seq_name: None},
            'CLASSES_TO_EVAL': ['pedestrian'],
            'BENCHMARK': 'custom',
            'SPLIT_TO_EVAL': 'train',
            'TRACKERS_TO_EVAL': [tracker_name],
            'SKIP_SPLIT_FOL': True,
            'PRINT_CONFIG': False,
        }

        dataset = MotChallenge2DBox(dataset_config)
        
        hota_metric = HOTA()
        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config['DISPLAY_LESS_PROGRESS'] = True
        evaluator = trackeval.Evaluator(eval_config)
        eval_results, _ = evaluator.evaluate([dataset], [hota_metric])

        dataset_name = dataset.get_name()
        try:
            results = eval_results[dataset_name][tracker_name][seq_name]['pedestrian']['HOTA']
        except KeyError:
            raise RuntimeError("Failed to extract results. Check if GT classes match.")

        def get_scalar(val):
            if isinstance(val, np.ndarray):
                return float(np.mean(val))
            return float(val)

        metrics = {
            'HOTA': get_scalar(results.get('HOTA', 0.0)),
            'DetA': get_scalar(results.get('DetA', 0.0)),
            'AssA': get_scalar(results.get('AssA', 0.0)),
            'LocA': get_scalar(results.get('LocA', 0.0)),
        }

        print("\n" + "=" * 50)
        print("HOTA RESULTS (official)")
        print("=" * 50)
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

        # Generate visual outputs if output_dir was passed
        if output_dir:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            # Metrics plot
            plot_metrics(metrics, out_dir / "hota_metrics.png")

            # Frame montage (if video_path provided)
            if video_path:
                save_frame_examples(video_path, Path(ground_truth_path), Path(tracker_csv_path), out_dir / "frames")
                
            # Save metrics in JSON
            import json
            with open(out_dir / "hota_results.json", "w") as f:
                json.dump(metrics, f, indent=2)
            print(f"\nResults saved to {out_dir}")

        return metrics