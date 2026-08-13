# Animal Tracking and Behavior Analysis Pipeline

This repository contains the source code and scripts developed for an undergraduate thesis that investigates **identity fragmentation in multi-object tracking** applied to puppies in dog shelters.

The pipeline integrates:

- Animal detection with YOLO
- Tracking with FastTracker (optimized parameters)
- Behavior classification
- Post‑processing with cardinality constraints
- Evaluation using the HOTA metric
- Routine visualizations and transition analysis

---

## Project Structure

```
codes_vers2/
├── tracking_analysis/          # Main package
│   ├── config.py
│   ├── data/                   # Dataset preparation
│   ├── evaluation/             # Format conversion and HOTA computation
│   ├── pipelines/              # Detection, tracking, and behavior pipelines
│   ├── postprocessing/         # Force identities and generate visualizations
│   ├── tuning/                 # FastTracker parameter optimization
│   ├── utils/                  # Utility functions
│   └── visualization/          # Plot generation
├── scripts/                    # Execution scripts
├── models/                     # Model weights (.pt)
├── datasets/                   # Images and annotations (not versioned)
├── outputs/                    # Generated results (not versioned)
├── ground_truth/               # MOT annotations (not versioned)
├── requirements.txt
└── README.md
```

> **Note:** The `datasets/`, `outputs/`, `models/`, and `ground_truth/` folders are typically not committed to the repository. They can be reproduced using the scripts.

---

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Main libraries: `ultralytics`, `opencv-python`, `pandas`, `numpy`, `matplotlib`, `networkx`, `trackeval`.

---

## Quick Start

### Full pipeline for one video (PowerShell)

```powershell
.\run_full_pipeline.ps1 -VideoPath "..\Data\raw\first_puppies_labrador.mp4" `
    -OutputDir "outputs\first_puppies_labrador" `
    -ExpectedDogs 6 -Device 0
```

### Full pipeline with Ground Truth for HOTA

```powershell
.\run_full_pipeline.ps1 -VideoPath "..\Data\raw\first_puppies_labrador.mp4" `
    -OutputDir "outputs\first_puppies_labrador" `
    -ExpectedDogs 6 -Device 0 `
    -GroundTruth "ground_truth\first_puppies_labrador_gt.txt"
```

### Start from a specific step

```powershell
.\run_full_pipeline.ps1 -VideoPath "..\Data\raw\first_puppies_labrador.mp4" `
    -OutputDir "outputs\first_puppies_labrador" `
    -ExpectedDogs 6 -Device 0 -StartAt 4
```

The `StartAt` parameter can range from 1 to 7 and allows resuming the pipeline from a specific point.

---

## Individual Scripts

| Script | Description |
|--------|-------------|
| `run_model_comparison.py` | Grid search for detection models (confidence and IoU) |
| `run_tracker_comparison.py` | Compares trackers (ALL, TOP, or BEST) and generates metrics |
| `run_behaviour_tracking.py` | Tracking + behavior classification |
| `run_visualization.py` | Generates behavior plots from CSV |
| `run_train_dog_detector.py` | Trains a YOLO detector with the COCO-Dog dataset |
| `run_tuning_experiment.py` | FastTracker optimization (single and combined) |
| `run_post_processing.py` | Forces N identities and generates visualizations |
| `run_evaluation.py` | Converts Label Studio JSON → MOT and computes HOTA |
| `run_multirace_analysis.py` | Multi-breed detector analysis (baseline, multi-breed, LOO) |
| `run_multirace_behaviour_analysis.py` | Multi-breed behavior classifier analysis |
| `run_full_pipeline.ps1` | Automates all pipeline steps |

To see the options for each script:

```bash
python scripts/<script>.py --help
```

---

## Output Structure

Results for each video are organized into numbered subfolders:

```
outputs/<video>/
├── 1_Model_Comparison/          # Detection grid search
├── 2_Tracker_Validation/        # Tracking with optimized FastTracker
├── 3_Behaviour_Validation/      # Tracking + behavior
├── 4_Behavior_Graphs/           # Raw behavior plots
├── 5_Post_Processing/           # Forced IDs and visualizations
├── 6_Forced_Behavior_Graphs/    # Plots with corrected IDs
└── 7_HOTA_Validation/           # HOTA metrics and example frames
```

---

## Multi-Breed Case Study

The repository also includes scripts for training and evaluating detectors and classifiers with different breed compositions:

- **Baseline per breed**: one breed for training
- **Multi-breed**: all breeds combined
- **Leave-One-Out**: trains with two breeds and tests on the third

Example:

```bash
python scripts/run_multirace_analysis.py --device 0 --epochs 100
python scripts/run_multirace_behaviour_analysis.py --device 0 --epochs 200
```

Results are saved in `outputs/multirace_analysis/`.
