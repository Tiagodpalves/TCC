# tracking_analysis/config.py
"""
Central configurations for detection, tracking, and behavior experiments.
"""

from pathlib import Path

# Video and model paths (default values)
DEFAULT_VIDEO_PATH = Path("../Data/raw/puppy_cam_short.mp4")
DEFAULT_DOG_MODEL_PATH = Path("./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt")
DEFAULT_BEHAVIOR_MODEL_PATH = Path(
    "./models/runs_behavior/runs_behavior/dog_behavior_from_best_v1/weights/best.pt"
)

# Models for detection comparison
MODELS = {
    "YOLO Default": "yolo26s.pt",
    "YOLO COCO and Stanford": "./models/coco_model_train/weights/best.pt",
    "YOLO Stanford Dogs": "./models/model_stanford/model_stanford_train/weights/best.pt",
    "YOLO Tiago": "./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt",
}

# Available trackers (mapping label -> .yaml file)
TRACKERS = {
    "BoT-SORT": "botsort.yaml",
    "ByteTrack": "bytetrack.yaml",
    "OC-SORT": "ocsort.yaml",
    "Deep OC-SORT": "deepocsort.yaml",
    "FastTracker": "fasttrack.yaml",
    "TrackTrack": "tracktrack.yaml",
    "BoT-SORT-ReID": "botsort_tracker.yaml",
    "Deep OC-SORT-ReID": "deepocsort_tracker.yaml",
    "TrackTrack-ReID": "tracktrack_tracker.yaml",
}

# Selected trackers for the final stage (after initial filtering)
TOP_TRACKERS = {
    "FastTracker": "fasttrack.yaml",
    "ByteTrack": "bytetrack.yaml",
    "BoT-SORT": "botsort.yaml",
    "FastTracker-BEST": "./trackers/fasttrack_best.yaml"
}

BEST_TRACKER = {
    "FastTracker-BEST": "./trackers/fasttrack_best.yaml"
}

# Default hyperparameters
CONF_THRESHOLD_DETECTION = 0.25      # confidence for dog detection
CONF_THRESHOLD_BEHAVIOR = 0.25       # confidence for behavior classification
IOU_THRESHOLD = 0.30                 # IoU for behavior<->track matching
IMG_SIZE = 640
EXPECTED_DOGS = 6                    # ground truth number of dogs in main video
SMOOTH_WINDOW = 30                   # frames for timeline smoothing
MAX_TRAIL_LENGTH = 60                # length of visual trail

# Grid search configurations (model_comparison)
CONF_THRESHOLDS = [0.10, 0.25, 0.40, 0.60]
IOU_THRESHOLDS = [0.30, 0.50, 0.70]

CONF_BEST_THRESHOLDS = [0.25]
IOU_BEST_THRESHOLDS = [0.30]
# Output directories (relative to project)
OUTPUT_DIR = Path("outputs")