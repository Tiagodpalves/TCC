"""
Main package for animal tracking and behavior analysis.
"""

# Expõe as funções principais diretamente no pacote
from .pipelines.detection_comparison import run_detection_comparison
from .pipelines.tracker_comparison import run_tracker_comparison
from .pipelines.behaviour_tracking import process_tracking_and_behavior
from .pipelines.video_annotator import generate_annotated_tracking_videos
from .visualization.behaviour_plots import generate_all_behavior_graphs

__all__ = [
    "run_detection_comparison",
    "run_tracker_comparison",
    "process_tracking_and_behavior",
    "generate_annotated_tracking_videos",
    "generate_all_behavior_graphs",
]