<#
.SYNOPSIS
    Runs the full tracking and behavior analysis pipeline on a video.
.DESCRIPTION
    Runs the steps:
    1. Detection grid search
    2. Tracking with BEST configuration
    3. Tracking + behavior
    4. Behavior graphs (raw data)
    5. Post‑processing (force IDs)
    6. Behavior graphs (forced IDs)
    7. HOTA evaluation (if ground truth is available)
.PARAMETER VideoPath
    Path to the input video file.
.PARAMETER OutputDir
    Base output directory (numbered subfolders will be created).
.PARAMETER ExpectedDogs
    Expected number of dogs in the video (default: 6).
.PARAMETER Device
    Inference device ('0' for GPU, 'cpu' for CPU, default: '0').
.PARAMETER GroundTruth
    Optional path to the MOT ground truth file for HOTA evaluation.
.PARAMETER StartAt
    Initial step (1 to 7). Allows resuming the pipeline from a specific point.
.PARAMETER DogModel
    Path to the dog detection model. If not provided, uses the project default model.
.PARAMETER BehaviorModel
    Path to the behavior classification model. If not provided, uses the project default model.
.PARAMETER TrackerConfig
    Path to the FastTracker YAML configuration file.
.PARAMETER TrackerName
    Tracker name used in output files.
.EXAMPLE
    .\run_full_pipeline.ps1 -VideoPath "../Data/raw/my_video.mp4" -OutputDir "outputs/my_video" -ExpectedDogs 6 -Device 0 -StartAt 1
.NOTES
    Requires Python with a configured environment (conda activate yolo_env) and all scripts available in the project PATH.
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$VideoPath,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [ValidateRange(1, 100)]
    [int]$ExpectedDogs = 6,

    [ValidateSet("0", "cpu")]
    [string]$Device = "0",

    [string]$GroundTruth = "",

    [ValidateRange(1, 7)]
    [int]$StartAt = 1,

    [string]$DogModel = "./models/dog_realTest_v1/dog_realTest_v1/weights/best.pt",

    [string]$BehaviorModel = "./models/behavior_retrained/unified_up/weights/best.pt",

    [string]$TrackerConfig = "./trackers/fasttrack_best.yaml",

    [string]$TrackerName = "FastTrackerBEST"
)

$Green = "Green"
$Yellow = "Yellow"
$Red = "Red"

function Write-Step {
    param([string]$Message)
    Write-Host ================" -ForegroundColor $Yellow
    Write-Host " $Message" -ForegroundColor $Yellow
    Write-Hos================" -ForegroundColor $Yellow
}

function Invoke-Step {
    param([string]$StepName, [string]$Command)
    Write-Step "$StepName"
    Write-Host "Command: $Command"
    try {
        Invoke-Expression $Command
        if ($LASTEXITCODE -ne 0) {
            throw "Exit code: $LASTEXITCODE"
        }
        Write-Host "$StepName completed successfully." -ForegroundColor $Green
    } catch {
        Write-Host "ERROR in step: $StepName" -ForegroundColor $Red
        Write-Host $_ -ForegroundColor $Red
        exit 1
    }
}

# Execution summary
Write-Step "Pipeline start"
Write-Host "Video        : $VideoPath"
Write-Host "Output       : $OutputDir"
Write-Host "Expected dogs: $ExpectedDogs"
Write-Host "Device       : $Device"
Write-Host "Initial step : $StartAt"
Write-Host "Dog model    : $DogModel"
Write-Host "Behavior model: $BehaviorModel"
Write-Host "Tracker config: $TrackerConfig"
Write-Host ""

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

# Fixed output directories (depend on OutputDir)
$Out1 = Join-Path $OutputDir "1_Model_Comparison"
$Out2 = Join-Path $OutputDir "2_Tracker_Validation"
$Out3 = Join-Path $OutputDir "3_Behaviour_Validation"
$Out4 = Join-Path $OutputDir "4_Behavior_Graphs"
$Out5 = Join-Path $OutputDir "5_Post_Processing"
$Out6 = Join-Path $OutputDir "6_Forced_Behavior_Graphs"
$Out7 = Join-Path $OutputDir "7_HOTA_Validation"

# Step 1: Detection grid search
if ($StartAt -le 1) {
    Invoke-Step "1. Model Comparison" `
        "python scripts/run_model_comparison.py --video `"$VideoPath`" --output `"$Out1`" --device $Device --use_best_config"
}

# Step 2: Tracking with TOP configuration (includes FastTracker-BEST)
if ($StartAt -le 2) {
    Invoke-Step "2. Tracker Validation" `
        "python scripts/run_tracker_comparison.py --video `"$VideoPath`" --model `"$DogModel`" --output `"$Out2`" --trackers TOP --expected-dogs $ExpectedDogs --conf 0.25 --device $Device"
}

# Step 3: Tracking + behavior
if ($StartAt -le 3) {
    Invoke-Step "3. Behaviour Tracking" `
        "python scripts/run_behaviour_tracking.py --video `"$VideoPath`" --dog-model `"$DogModel`" --behavior-model `"$BehaviorModel`" --output `"$Out3`" --tracker-config `"$TrackerConfig`" --tracker-name $TrackerName --conf-track 0.25 --device $Device"
}

# Locate required CSVs (independent of StartAt)
$CsvBehavior = Get-ChildItem -Path $Out3 -Filter "*behavior_timeline*.csv" -ErrorAction SilentlyContinue | Select-Object -First 1
$TrackerCsv  = Get-ChildItem -Path $Out2 -Recurse -Filter "*frame_level.csv" -ErrorAction SilentlyContinue | Select-Object -First 1

# Step 4: Behavior graphs (raw data)
if ($StartAt -le 4) {
    if (-not $CsvBehavior) {
        Write-Host "WARNING: Behavior CSV not found in $Out3. Skipping raw graphs." -ForegroundColor $Yellow
    } else {
        Invoke-Step "4. Behavior Graphs (raw)" `
            "python scripts/run_visualization.py --data `"$($CsvBehavior.FullName)`" --output `"$Out4`" --fps 30"
    }
}

# Step 5: Post‑processing (force IDs)
if ($StartAt -le 5) {
    if (-not $TrackerCsv) {
        Write-Host "WARNING: Tracker CSV not found. Skipping post‑processing." -ForegroundColor $Yellow
    } elseif (-not $CsvBehavior) {
        Write-Host "WARNING: Behavior CSV not found. Skipping post‑processing." -ForegroundColor $Yellow
    } else {
        Invoke-Step "5. Post Processing" `
            "python scripts/run_post_processing.py --tracker-csv `"$($TrackerCsv.FullName)`" --behavior-csv `"$($CsvBehavior.FullName)`" --original-video `"$VideoPath`" --output-dir `"$Out5`" --expected-dogs $ExpectedDogs"

        # Step 6: Forced IDs behavior graphs
        if ($StartAt -le 6) {
            $ForcedBehaviorCsv = Join-Path $Out5 "forced_behavior.csv"
            if (Test-Path $ForcedBehaviorCsv) {
                Invoke-Step "6. Behavior Graphs (forced IDs)" `
                    "python scripts/run_visualization.py --data `"$ForcedBehaviorCsv`" --output `"$Out6`" --fps 30"
            } else {
                Write-Host "WARNING: forced_behavior.csv not found in $Out5. Skipping forced graphs." -ForegroundColor $Yellow
            }
        }
    }
}

# Step 7: HOTA evaluation (optional)
if ($StartAt -le 7) {
    if ($GroundTruth -ne "" -and (Test-Path $GroundTruth)) {
        $BESTTrackerCsv = Join-Path $Out2 "FastTracker-BEST\FastTracker-BEST_frame_level.csv"
        if (-not (Test-Path $BESTTrackerCsv)) {
            Write-Host "WARNING: FastTracker-BEST CSV not found in $BESTTrackerCsv. Skipping HOTA." -ForegroundColor $Yellow
        } else {
            Invoke-Step "7. HOTA Evaluation" `
                "python scripts/run_evaluation.py hota --ground-truth `"$GroundTruth`" --tracker-csv `"$BESTTrackerCsv`" --output-dir `"$Out7`" --video `"$VideoPath`""
        }
    } else {
        Write-Host "Ground truth not provided or not found. Skipping HOTA evaluation." -ForegroundColor $Yellow
    }
}

Write-Host "`nPipeline finished! Results in: $OutputDir" -ForegroundColor $Green