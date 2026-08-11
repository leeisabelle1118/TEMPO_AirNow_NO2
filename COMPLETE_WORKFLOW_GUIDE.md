# Complete Workflow Guide: TEMPO-AirNow NO₂ Forecasting

This guide walks through every step of the TEMPO-AirNow forecasting pipeline with examples and explanations.

---

## Table of Contents

1. [Setup & Installation](#setup--installation)
2. [Phase 1: Data Loading](#phase-1-data-loading)
3. [Phase 2: Preprocessing](#phase-2-preprocessing)
4. [Phase 3: Training](#phase-3-training)
5. [Phase 4: Evaluation](#phase-4-evaluation)
6. [Advanced Topics](#advanced-topics)
7. [Debugging & Optimization](#debugging--optimization)

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- ~50 GB disk space for TEMPO + AirNow raw data
- NVIDIA GPU recommended (training is 10-100x faster)

### Step 1: Clone and Install

```bash
cd /mnt/data3/isybelle1118/TEMPO_AirNow_NO2
source .venv/bin/activate  # or create new venv
pip install -r requirements.txt
```

### Step 2: Verify Installation

```bash
# Test imports
python -c "
from src.tempo_airnow_no2 import config, preprocessing, dataset
print('✓ All modules imported successfully')
print(f'✓ Predictors: {len(config.ACTIVE_PREDICTORS)}')
"
```

---

## Phase 1: Data Loading

### Input Data Structure

You need two data sources:

**A) TEMPO NO₂_L3_V03 Data** (NASA satellite)
```
data/raw/TEMPO_NO2_L3_V03/
├── 2024-01-01_TEMPO_L3_NO2_00.nc
├── 2024-01-02_TEMPO_L3_NO2_00.nc
└── ...
```

**B) AirNow Data** (Ground stations)
```
data/raw/AirNow/
├── AirNow_2024_01.csv
├── AirNow_2024_02.csv
└── ...

Format: timestamp, station_id, latitude, longitude, NO2_concentration
```

### Step 1: Merge TEMPO + AirNow

```bash
python scripts/load_data.py \
  --tempo-root data/raw/TEMPO_NO2_L3_V03 \
  --airnow-root data/raw/AirNow \
  --output-csv data/processed/modeling_dataframe.csv \
  --location-decimals 2 \
  --time-tolerance 30min
```

**What it does:**
- Loads all TEMPO NetCDF files from directory tree
- Loads all AirNow CSV files from directory tree
- Rounds location to 2 decimal places (≈1 km precision)
- Finds nearest TEMPO observation within ±30 minutes of each AirNow measurement
- Engineers temporal features: `hour_of_day`, `day_of_week`, cyclical features, etc.

**Output** (`modeling_dataframe.csv`):
```python
import pandas as pd

df = pd.read_csv("data/processed/modeling_dataframe.csv")
print(df.head())
print(df.shape)  # e.g., (45000, 35)
print(df.columns)
# Index(['timestamp', 'site_id', 'latitude', 'longitude', 'airnow_no2',
#        'tempo_no2', 'tempo_local_max', 'tempo_local_spatial_variance',
#        'blh', 'thermal_inversion_proxy', 'u10', 'v10', 't2m', 'd2m',
#        'sp', 'tcc', 'solar_zenith_angle', 'traffic_proximity_index',
#        'distance_to_major_road_km', 'pop', 'elev', 'distance_to_coast_km',
#        'wc_built', 'hour_of_day', 'day_of_week', 'is_weekend', 'month',
#        'season', 'doy_sin', 'doy_cos', ...], dtype=object)

# Check for missing values
print(df.isnull().sum())  # Many missing values are expected (OK)
```

---

## Phase 2: Preprocessing

### Understanding Missing Data

Raw data is inherently sparse:
- TEMPO only observes 1-2 times per day per location (satellite pass)
- AirNow stations may have equipment downtime (hours to days)
- Gaps > 3 hours are rare but signal equipment failure

### Step 1: Reindex & Impute

```bash
python scripts/preprocess.py \
  --input data/processed/modeling_dataframe.csv \
  --output data/processed/modeling_preprocessed.csv \
  --max-gap-hours 3
```

**Behind the Scenes:**

```python
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps

df_raw = pd.read_csv("data/processed/modeling_dataframe.csv")

df_processed = process_missing_data_and_gaps(
    df_raw,
    station_col="site_id",
    max_gap_hours=3,
)

print(df_processed.head())
# New columns added:
# - is_target_imputed (0=observed, 1=interpolated)
# - tempo_available (0=missing/night/clouds, 1=observed)

print(df_processed[["airnow_no2", "is_target_imputed", "tempo_no2", "tempo_available"]])
```

**Output** (`modeling_preprocessed.csv`):

| Column | Type | Meaning |
|---|---|---|
| `airnow_no2` | float | Ground truth (may be interpolated) |
| `is_target_imputed` | int (0/1) | 1 if interpolated, 0 if observed |
| `tempo_no2` | float | Satellite observation (0.0 if missing) |
| `tempo_available` | int (0/1) | 1 if TEMPO present, 0 if missing |

### Step 2: Inspect Gap Statistics

```python
from src.tempo_airnow_no2.preprocessing import validate_gap_continuity

df_processed = pd.read_csv("data/processed/modeling_preprocessed.csv")

gap_report = validate_gap_continuity(df_processed, max_allowed_gap_hours=3)
print(f"Short gaps (≤3 hours) imputed: {len(gap_report['short_gaps'])}")
print(f"Long gaps (>3 hours) preserved: {len(gap_report['long_gaps'])}")

# Example output:
# Short gaps (≤3 hours) imputed: 247
# Long gaps (>3 hours) preserved: 12
```

### Data Quality Checks

```python
# Check imputation ratio
imputed = df_processed["is_target_imputed"].sum()
total = len(df_processed)
print(f"Imputed rows: {imputed}/{total} ({100*imputed/total:.1f}%)")

# Check TEMPO availability
tempo_avail = df_processed["tempo_available"].sum()
print(f"TEMPO observations: {tempo_avail}/{total} ({100*tempo_avail/total:.1f}%)")

# Per-station statistics
for station in df_processed["site_id"].unique()[:3]:  # first 3 stations
    station_df = df_processed[df_processed["site_id"] == station]
    imputed_pct = 100 * station_df["is_target_imputed"].mean()
    tempo_pct = 100 * station_df["tempo_available"].mean()
    print(f"{station}: {imputed_pct:.1f}% imputed, {tempo_pct:.1f}% TEMPO available")
```

---

## Phase 3: Training

### Overview

Training creates:
1. Temporal sequences (24-hour lookback windows)
2. Gap-aware Dataset (skips windows spanning long outages)
3. Hybrid GNN model (spatial + temporal)

### Step 1: Choose Model Family

```bash
# Option A: GNN-Transformer (attention-based temporal modeling)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --max-iter 500 \
  --patience 10 \
  --loss-type mse

# Option B: GNN-Mamba (state-space temporal modeling)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_mamba \
  --max-iter 500 \
  --patience 10 \
  --loss-type mse
```

### Step 2: Behind-the-Scenes Workflow

```python
# This is what scripts/train.py does internally:

from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps
from src.tempo_airnow_no2.splits import split_by_date_ranges, STRICT_SPLIT_WINDOWS
from src.tempo_airnow_no2.dataset import create_dataloaders
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS
from src.tempo_airnow_no2.training import train_model_chronological

# 1. Load data
df = pd.read_csv("data/processed/modeling_preprocessed.csv")

# 2. Split chronologically (train/val/test)
split = split_by_date_ranges(df, windows=STRICT_SPLIT_WINDOWS)
df_train = split["train"]
df_val = split["validation"]
df_test = split["test"]

# 3. Create gap-aware DataLoaders
dataloaders = create_dataloaders(
    train_df=df_train,
    val_df=df_val,
    test_df=df_test,
    feature_columns=ACTIVE_PREDICTORS,
    sequence_length=24,
    batch_size=32,
)

# 4. Train model
artifacts = train_model_chronological(
    modeling_df=df,
    model_family="gnn_transformer",
    model_out="models/gnn_transformer.joblib",
    artifacts_out="outputs/gnn_transformer/training_artifacts.json",
    max_iter=500,
    patience=10,
    loss_type="mse",
)

print(f"Validation RMSE: {artifacts['rmse_val']:.2f} ppb")
print(f"Validation R²: {artifacts['r2_val']:.4f}")
```

### Step 3: Monitor Training

Training saves checkpoints and stops early if validation loss plateaus:

```bash
# Watch training progress
tail -f outputs/gnn_transformer/training_artifacts.json

# Expected output (after 500 iterations):
# {
#   "model_type": "gnn_transformer",
#   "rmse_val": 3.54,
#   "r2_val": 0.5926,
#   "mae_val": 2.84,
#   "rmse_train": 3.12,
#   "iterations_completed": 500,
#   "patience_used": 3,
#   "training_time_seconds": 1247.3,
# }
```

### Advanced: Loss Function Selection

```bash
# Option 1: Standard MSE (default)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --loss-type mse

# Option 2: Weighted MSE (up-weight high concentrations)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --loss-type weighted_mse \
  --alpha 1.0

# Option 3: Huber loss (robust to spikes)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --loss-type huber
```

---

## Phase 4: Evaluation

### Step 1: Evaluate Model

```bash
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer
```

### Step 2: Review Metrics

```python
import json

with open("outputs/gnn_transformer/evaluation_metrics.json") as f:
    metrics = json.load(f)

print(f"Validation RMSE: {metrics['rmse_val']:.2f} ppb")
print(f"Validation R²: {metrics['r2_val']:.4f}")
print(f"Test RMSE: {metrics['rmse_test']:.2f} ppb")
print(f"Test R²: {metrics['r2_test']:.4f}")

# Predictor importance
print("\nTop 5 Important Features:")
importance = sorted(metrics['predictor_importance'].items(), key=lambda x: x[1], reverse=True)
for name, score in importance[:5]:
    print(f"  {name}: {score:.3f}")
```

### Step 3: View Diagnostic Plots

```bash
# List all generated plots
ls -lh outputs/gnn_transformer/

# View plots
file outputs/gnn_transformer/1_*.png
# ├── 1_actual_vs_predicted_timeseries_validation.png
# ├── 1_actual_vs_predicted_timeseries_test.png
# ├── 1_scatter_actual_vs_pred.png
# └── 1_residuals_over_time.png

file outputs/gnn_transformer/2_*.png
# ├── 2_training_loss_iterations.png
# ├── 2_actual_vs_predicted_timeseries_validation.png
# ├── 2_actual_vs_predicted_timeseries_test.png
# ├── 2_scatter_actual_vs_pred.png
# └── 2_residuals_over_time.png
```

### Step 4: Compare Models

```bash
# Train both models
for model in gnn_transformer gnn_mamba; do
  python scripts/train.py \
    --dataset-csv data/processed/modeling_preprocessed.csv \
    --model-family $model
done

# Evaluate both
for model in gnn_transformer gnn_mamba; do
  python scripts/evaluate.py \
    --dataset-csv data/processed/modeling_preprocessed.csv \
    --model-family $model
done

# Compare metrics
python -c "
import json
import pandas as pd

models = ['gnn_transformer', 'gnn_mamba']
results = []

for model in models:
    with open(f'outputs/{model}/evaluation_metrics.json') as f:
        metrics = json.load(f)
    results.append({
        'Model': model,
        'RMSE (Val)': metrics['rmse_val'],
        'R² (Val)': metrics['r2_val'],
        'RMSE (Test)': metrics['rmse_test'],
        'R² (Test)': metrics['r2_test'],
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))
"
```

---

## Advanced Topics

### Topic 1: Custom Gap Thresholds

```python
# Use 6-hour threshold instead of default 3
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps

df_raw = pd.read_csv("data/processed/modeling_dataframe.csv")

df_processed = process_missing_data_and_gaps(
    df_raw,
    station_col="site_id",
    max_gap_hours=6,  # More tolerant of outages
)

df_processed.to_csv("data/processed/modeling_preprocessed_6h.csv", index=False)
```

### Topic 2: Weighted Loss for Imputed Targets

```python
# Down-weight imputed observations in training loss
import torch
from torch.utils.data import DataLoader

from src.tempo_airnow_no2.dataset import TemporalGraphDataset

dataset = TemporalGraphDataset(df_processed, feature_columns, sequence_length=24)
loader = DataLoader(dataset, batch_size=32, collate_fn=dataset.get_collate_fn())

for batch in loader:
    X = batch["X"]
    y = batch["y"]
    metadata = batch["metadata"]
    
    # Extract imputation flags
    is_imputed = torch.tensor(metadata["is_imputed"], dtype=torch.float32)
    
    # Compute loss
    pred = model(X)
    base_loss = criterion(pred, y)
    
    # Down-weight imputed targets by 50%
    weight = 1.0 - 0.5 * is_imputed
    weighted_loss = (base_loss * weight).mean()
```

### Topic 3: TEMPO Availability Analysis

```python
# Analyze why TEMPO data is missing
df_processed = pd.read_csv("data/processed/modeling_preprocessed.csv")

# Group by time of day
hourly_tempo = df_processed.groupby("hour_of_day")["tempo_available"].mean()
print("TEMPO Availability by Hour of Day:")
print(hourly_tempo.sort_index())

# Likely causes: missing at hours 0-5 (nighttime), lower at cloudy hours
```

### Topic 4: Station-Specific Performance

```python
# Evaluate model per-station
predictions = pd.read_csv("outputs/gnn_transformer/predictions_test.csv")

from sklearn.metrics import mean_squared_error, r2_score

station_results = []
for station in predictions["station_id"].unique():
    station_pred = predictions[predictions["station_id"] == station]
    
    rmse = np.sqrt(mean_squared_error(station_pred["y_true"], station_pred["y_pred"]))
    r2 = r2_score(station_pred["y_true"], station_pred["y_pred"])
    
    station_results.append({
        "Station": station,
        "RMSE": rmse,
        "R²": r2,
        "Samples": len(station_pred),
    })

df_station = pd.DataFrame(station_results).sort_values("RMSE")
print(df_station.to_string(index=False))
```

---

## Debugging & Optimization

### Issue: "Dataset is too small after preprocessing"

**Symptom**: Only 100 valid sequences, but input has 10,000 rows.

**Root Cause**: High percentage of un-imputed long gaps.

**Solution**:
```python
# Step 1: Check gap distribution
gap_report = validate_gap_continuity(df_processed)
print(f"Long gaps: {len(gap_report['long_gaps'])}")

# Step 2: Increase max_gap_hours threshold
df_processed = process_missing_data_and_gaps(
    df_raw,
    max_gap_hours=6,  # was 3
)

# Step 3: Re-check
gap_report = validate_gap_continuity(df_processed, max_allowed_gap_hours=6)
print(f"Now only {len(gap_report['long_gaps'])} gaps > 6 hours")
```

---

### Issue: "Model overfits on validation set"

**Symptom**: Train RMSE = 2.5 ppb, Val RMSE = 4.2 ppb (big gap).

**Root Cause**: Model complexity too high relative to data size.

**Solution**:
```bash
# Use smaller model (GNN-Mamba is simpler than GNN-Transformer)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_mamba \
  --patience 5  # Stop earlier
```

---

### Issue: "TEMPO missing values hurt model"

**Symptom**: Daytime predictions good, nighttime predictions bad (TEMPO unavailable).

**Root Cause**: Model relies too heavily on satellite features.

**Solution**:
```python
# Use tempo_available flag to mask loss
metadata = batch["metadata"]
tempo_mask = torch.tensor(metadata["tempo_available"], dtype=torch.float32)

# Only update gradients where TEMPO is present
loss = criterion(pred, y)
masked_loss = (loss * tempo_mask).mean()
```

---

### Performance Tuning

| Parameter | Improve Speed | Improve Accuracy | 
|---|---|---|
| `sequence_length` | Use 12 | Use 48 |
| `batch_size` | Use 128 | Use 16 |
| `max_iter` | Use 100 | Use 1000 |
| `patience` | Use 3 | Use 20 |

---

## End-to-End Pipeline Script

Here's a one-shot script that runs the entire pipeline:

```bash
#!/bin/bash
# Complete pipeline from raw data to evaluation

set -e  # Exit on error

TEMPO_ROOT="data/raw/TEMPO_NO2_L3_V03"
AIRNOW_ROOT="data/raw/AirNow"
MODEL="gnn_transformer"

echo "=========================================="
echo "TEMPO-AirNow Forecasting Pipeline"
echo "=========================================="

# Phase 1: Load & align
echo "[1/4] Loading and aligning TEMPO + AirNow..."
python scripts/load_data.py \
  --tempo-root "$TEMPO_ROOT" \
  --airnow-root "$AIRNOW_ROOT" \
  --output-csv data/processed/modeling_dataframe.csv

# Phase 2: Preprocess
echo "[2/4] Preprocessing (gap handling + flagging)..."
python scripts/preprocess.py \
  --input data/processed/modeling_dataframe.csv \
  --output data/processed/modeling_preprocessed.csv \
  --max-gap-hours 3

# Phase 3: Train
echo "[3/4] Training $MODEL model..."
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family "$MODEL" \
  --max-iter 500

# Phase 4: Evaluate
echo "[4/4] Evaluating and generating plots..."
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family "$MODEL"

echo "=========================================="
echo "✓ Pipeline complete!"
echo "Outputs: outputs/$MODEL/"
echo "=========================================="
```

Save as `run_pipeline.sh`, then:
```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

---

## Summary Checklist

- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Prepare raw data: `data/raw/TEMPO_NO2_L3_V03/`, `data/raw/AirNow/`
- [ ] Load & merge: `python scripts/load_data.py ...`
- [ ] Preprocess: `python scripts/preprocess.py ...`
- [ ] Train model: `python scripts/train.py ...`
- [ ] Evaluate: `python scripts/evaluate.py ...`
- [ ] Review plots: `ls outputs/<model>/*.png`
- [ ] Compare models: run both gnn_transformer and gnn_mamba

---

**For detailed API documentation, see [PREPROCESSING_DATASET_GUIDE.md](PREPROCESSING_DATASET_GUIDE.md)**
