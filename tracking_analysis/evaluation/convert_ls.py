# tracking_analysis/evaluation/convert_ls.py
"""Converts Label Studio JSON (VideoRectangle) to MOT format with full interpolation."""

import json
import cv2
from pathlib import Path


def convert_ls_json_to_mot(input_json: Path, output_mot: Path, video_path: str = None,
                           width: int = None, height: int = None, task_id: int = None):
    # Get dimensions and total frames
    if video_path:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Video not found: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    elif width is None or height is None:
        raise ValueError("Provide --video or --width and --height")
    else:
        raise ValueError("Provide --video to get the total frame count")
        
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    target_task = None
    
    # 1. If you explicitly passed task-id, retrieve it directly
    if task_id is not None:
        for task in data:
            if task.get('id') == task_id or task.get('task') == task_id:
                target_task = task
                break
    
    # 2. If not passed, take the first task in the JSON if there is only one, 
    # or attempt matching by total frame count if there are multiple.
    if not target_task:
        if len(data) == 1:
            target_task = data[0]
        else:
            # If the JSON has multiple mixed videos, look for the task with framesCount 
            # closest to the video's total frames, with a tolerance of 100 frames.
            best_task = None
            best_diff = float('inf')
            for task in data:
                task_frames = 0
                for ann in task.get('annotations', []):
                    for elem in ann.get('result', []):
                        if elem.get('type') == 'videorectangle':
                            task_frames = elem.get('value', {}).get('framesCount', 0)
                            break
                    if task_frames:
                        break
                if task_frames:
                    diff = abs(task_frames - total_frames)
                    if diff < best_diff:
                        best_diff = diff
                        best_task = task
            # 100-frame tolerance (approximately 3 seconds at 30 fps)
            if best_task and best_diff <= 100:
                target_task = best_task
            # If no task matched, use the first one as fallback
            elif len(data) > 0:
                target_task = data[0]

    if not target_task:
        raise RuntimeError("Could not find any valid annotation in JSON.")
    
    # From here on, process only target_task
    data = [target_task]
    
    mot_lines = []
    for task in data:
        for ann in task.get('annotations', []):
            for idx, elem in enumerate(ann.get('result', [])):
                if elem.get('type') != 'videorectangle':
                    continue
                
                track_id = idx + 1
                sequence = elem['value']['sequence']
                
                # Ensure keyframes are sorted by frame number
                sequence = sorted(sequence, key=lambda k: k['frame'])
                
                # Filter only keyframes with enabled=True (visible)
                enabled_seq = [kf for kf in sequence if kf.get('enabled', True)]
                if not enabled_seq:
                    continue
                
                # ---- Interpolation ----
                # First frame up to the first keyframe (repeats the first)
                first_frame = enabled_seq[0]['frame']
                if first_frame > 1:
                    x = (enabled_seq[0]['x'] / 100.0) * width
                    y = (enabled_seq[0]['y'] / 100.0) * height
                    w = (enabled_seq[0]['width'] / 100.0) * width
                    h = (enabled_seq[0]['height'] / 100.0) * height
                    for f in range(1, first_frame):
                        mot_lines.append(f"{f}, {track_id}, {x:.4f}, {y:.4f}, {w:.4f}, {h:.4f}, 1, 1, 1")
                
                # Interpolate between consecutive keyframes
                for i in range(len(enabled_seq) - 1):
                    kf1 = enabled_seq[i]
                    kf2 = enabled_seq[i + 1]
                    f1, f2 = kf1['frame'], kf2['frame']
                    
                    for f in range(f1, f2):
                        ratio = (f - f1) / (f2 - f1) if f2 > f1 else 0
                        x_pct = kf1['x'] + (kf2['x'] - kf1['x']) * ratio
                        y_pct = kf1['y'] + (kf2['y'] - kf1['y']) * ratio
                        w_pct = kf1['width'] + (kf2['width'] - kf1['width']) * ratio
                        h_pct = kf1['height'] + (kf2['height'] - kf1['height']) * ratio
                        
                        x = (x_pct / 100.0) * width
                        y = (y_pct / 100.0) * height
                        w = (w_pct / 100.0) * width
                        h = (h_pct / 100.0) * height
                        
                        mot_lines.append(f"{f}, {track_id}, {x:.4f}, {y:.4f}, {w:.4f}, {h:.4f}, 1, 1, 1")
                
                # Last keyframe to the end of the video
                last_frame = enabled_seq[-1]['frame']
                if last_frame <= total_frames:
                    x = (enabled_seq[-1]['x'] / 100.0) * width
                    y = (enabled_seq[-1]['y'] / 100.0) * height
                    w = (enabled_seq[-1]['width'] / 100.0) * width
                    h = (enabled_seq[-1]['height'] / 100.0) * height
                    for f in range(last_frame, total_frames + 1):
                        mot_lines.append(f"{f}, {track_id}, {x:.4f}, {y:.4f}, {w:.4f}, {h:.4f}, 1, 1, 1")
                    
    # Sort the final file by Frame and then by Track ID
    mot_lines.sort(key=lambda line: (int(line.split(',')[0]), int(line.split(',')[1])))
    
    with open(output_mot, 'w') as f:
        f.write('\n'.join(mot_lines) + '\n')
        
    print(f"MOT file generated with interpolation at: {output_mot}")