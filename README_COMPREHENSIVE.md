# TEMPO_AirNow_NO2: Satellite-Informed Air Quality Forecasting

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)

A production-grade framework for predicting ground-level NO₂ concentrations from NASA TEMPO satellite data using hybrid Graph Neural Networks (GNN) with transformer and state-space components.

**Key Features:**
- ✅ Structured missing data handling with configurable gap thresholds
- ✅ TEMPO satellite availability flagging (nighttime/cloud-aware)
- ✅ Gap-aware temporal sequence generation for GNNs
- ✅ Hybrid architectures: GNN-Transformer + GNN-Mamba
- ✅ Chronological train/val/test split with strict integrity
- ✅ 22-predictor schema with unified feature configuration
- ✅ End-to-end evaluation with diagnostic plots

---

## Quick Start

### Installation

```bash
# Clone and install
git clone <repo_url>
cd TEMPO_AirNow_NO2
pip install -r requirements.txt
```

### 5-Minute Example

```bash
# 1. Build modeling dataframe (align TEMPO + AirNow)
python scripts/load_data.py \
  --tempo-root data/raw/TEMPO_NO2_L3_V03 \
  --airnow-root data/raw/AirNow \
  --output-csv data/processed/modeling_dataframe.csv

# 2. Preprocess: handle gaps, flag satellite availability
python scripts/preprocess.py \
  --input data/processed/modeling_dataframe.csv \
  --output data/processed/modeling_preprocessed.csv \
  --max-gap-hours 3

# 3. Train GNN-Transformer (or GNN-Mamba)
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --max-iter 500

# 4. Evaluate and generate diagnostics
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer

# 5. View results
ls outputs/gnn_transformer/
# ├── 1_*.png          (evaluation plots: timeseries, scatter, residuals)
# ├── 2_*.png          (training plots: loss curves)
# ├── training_artifacts.json
# └── evaluation_metrics.json
```

---

## Project Structure

```
TEMPO_AirNow_NO2/
├── data/
│   ├── raw/
│   │   ├── TEMPO_NO2_L3_V03/     ← TEMPO satellite data (NetCDF)
│   │   └── AirNow/               ← Ground stations (CSV)
│   └── processed/
│       ├── modeling_dataframe.csv          (raw aligned data)
│       └── modeling_preprocessed.csv       (gap-imputed + flagged)
│
├── models/
│   ├── gnn_transformer.joblib
│   └── gnn_mamba.joblib
│
├── outputs/
│   ├── 1_data_sources_provenance.png       (data source infographic)
│   ├── gnn_transformer/
│   │   ├── 1_actual_vs_predicted_timeseries_validation.png
│   │   ├── 1_scatter_actual_vs_pred.png
│   │   ├── 1_residuals_over_time.png
│   │   ├── 2_training_loss_iterations.png
│   │   ├── 2_*.png (train/val/test splits)
│   │   ├── training_artifacts.json
│   │   └── evaluation_metrics.json
│   └── gnn_mamba/
│       └── [same as gnn_transformer]
│
├── scripts/
│   ├── load_data.py                       (Step 1: align TEMPO + AirNow)
│   ├── preprocess.py                      (Step 2: handle gaps, impute)
│   ├── train.py                           (Step 3: train model)
│   ├── evaluate.py                        (Step 4: evaluate + plots)
│   ├── generate_datasource_diagram.py     (Step 5: visualization)
│   └── test_preprocessing_dataset.py      (testing)
│
├── src/
│   └── tempo_airnow_no2/
│       ├── __init__.py
│       ├── baseline.py                    (legacy baseline)
│       ├── config.py                      (22-predictor schema)
│       ├── data_loading.py                (TEMPO/AirNow loaders)
│       ├── dataset.py                     (PyTorch Dataset)
│       ├── evaluation.py                  (metrics + plots)
│       ├── features.py                    (feature engineering)
│       ├── graph.py                       (kNN graph)
│       ├── model_families.py              (arch definitions)
│       ├── preprocessing.py               (gap handling)
│       ├── splits.py                      (chronological split)
│       ├── training.py                    (training loop)
│       └── models/
│           ├── gnn_transformer.py         (Transformer GNN)
│           ├── gnn_mamba.py               (Mamba GNN)
│           ├── shared_graph.py            (kNN spatial aggregation)
│           └── shared_sequence.py         (temporal lookback)
│
├── PREPROCESSING_DATASET_GUIDE.md          (detailed API docs)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Data Pipeline

### Step 1: Load & Align (→ `modeling_dataframe.csv`)

```
TEMPO Files (NetCDF)    AirNow Files (CSV)
       ↓                       ↓
Load TEMPO Feature        Extract NO₂ + Location
       ↓                       ↓
    Align by Time & Location (30 min tolerance)
       ↓
Merge Alignments + Engineer Features
    (hour_of_day, day_of_week, day_of_year_sin/cos, etc.)
       ↓
modeling_dataframe.csv
├── timestamp (UTC hourly)
├── site_id (station ID)
├── airnow_no2 (ppb, target)
├── tempo_no2 (ppb, satellite)
├── ERA5 meteorology (blh, u10, v10, t2m, d2m, sp, tcc, ...)
├── Solar & Geography (solar_zenith_angle, distance_to_coast, ...)
└── Temporal features (hour_sin, hour_cos, day_of_week_sin, ...)
```

**Output Columns** (22 features in `ACTIVE_PREDICTORS`):

| Category | Features | Count |
|---|---|---|
| **Satellite (TEMPO)** | tempo_no2, tempo_local_max, tempo_local_spatial_variance | 3 |
| **ERA5 Meteorology** | blh, thermal_inversion_proxy, u10, v10, t2m, d2m, sp, tcc | 8 |
| **Solar** | solar_zenith_angle | 1 |
| **Geographic** | traffic_proximity_index, distance_to_major_road_km, pop, elev, distance_to_coast_km, wc_built | 6 |
| **Temporal** | hour_sin, hour_cos, day_of_week_sin, is_weekend | 4 |
| **Total** | | **22** |

---

### Step 2: Preprocess → Gap Handling (→ `modeling_preprocessed.csv`)

Converts sparse hourly data into continuous sequences with intelligent imputation.

#### Operations Per Station:

1. **Hourly Reindexing**
   - Creates continuous hourly grid: `pd.date_range(min, max, freq="1h")`
   - Missing hours become rows of NaN

2. **TEMPO Availability Flagging** → `tempo_available` (binary)
   - Captures original TEMPO presence (before imputation)
   - 1 = satellite data existed; 0 = missing/nighttime/clouds
   - Allows models to learn satellite availability patterns

3. **Short-Gap Imputation** (≤ 3 hours) → `is_target_imputed` (binary)
   - Target (`airnow_no2`) linearly interpolated
   - ERA5 meteorology interpolated
   - Rows marked: `is_target_imputed = 1` (imputed) or `0` (observed)

4. **Long-Gap Preservation** (> 3 hours)
   - Target left as NaN (prevents sequence spanning unknown periods)
   - Satellite (`tempo_no2`) filled with 0.0 (flagged by `tempo_available=0`)
   - Prevents temporal leakage

5. **Remaining NaN Filling**
   - Non-critical features filled with column medians

#### Example: 3-Hour Gap in Data

```
Before Preprocessing:
Hour 0: airnow_no2=50.2
Hour 1: airnow_no2=NaN
Hour 2: airnow_no2=NaN
Hour 3: airnow_no2=NaN
Hour 4: airnow_no2=51.1

After Preprocessing:
Hour 0: airnow_no2=50.2,  is_target_imputed=0
Hour 1: airnow_no2=50.5,  is_target_imputed=1  ← interpolated
Hour 2: airnow_no2=50.8,  is_target_imputed=1  ← interpolated
Hour 3: airnow_no2=51.0,  is_target_imputed=1  ← interpolated
Hour 4: airnow_no2=51.1,  is_target_imputed=0
```

```python
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps

df_processed = process_missing_data_and_gaps(
    df_raw,
    station_col="site_id",
    max_gap_hours=3,
)
```

---

### Step 3: Create Sequences (→ PyTorch DataLoaders)

Converts continuous hourly data into 24-hour lookback sequences for GNN training.

#### Gap-Aware Validation:

Each sequence window (T=24 hours) is checked for:
1. ✅ **Hourly Contiguity**: All 24 timesteps have diff == 1 hour (no jumps)
2. ✅ **Target Validity**: No un-imputed NaN targets
3. ✅ **Station Isolation**: No cross-station contamination

#### Example: Sequence Generation

```
Continuous Hourly Data (station_id=S001):
t=0:  airnow_no2=50.2, is_target_imputed=0, tempo_no2=45.1
t=1:  airnow_no2=50.5, is_target_imputed=0, tempo_no2=45.3
...
t=23: airnow_no2=52.1, is_target_imputed=1, tempo_no2=46.2

↓ Generate Sequence for t=23 prediction:

Lookback Window (t=0 to t=23):
X ∈ ℝ^(24 × 22)     ← 24 timesteps × 22 features
y = 52.1 ppb         ← target at t=23
metadata = {
  "timestamp": 2024-01-01T23:00Z,
  "station": "S001",
  "is_imputed": 1,    ← target was imputed
}
```

```python
from src.tempo_airnow_no2.dataset import create_dataloaders

dataloaders = create_dataloaders(
    train_df=df_train,
    val_df=df_val,
    test_df=df_test,
    feature_columns=ACTIVE_PREDICTORS,
    sequence_length=24,
    batch_size=32,
)

for batch in dataloaders["train"]:
    X = batch["X"]                        # (32, 24, 22)
    y = batch["y"]                        # (32,)
    metadata = batch["metadata"]
    # metadata["is_imputed"] = [0, 1, 1, 0, ...]
```

---

## Configuration & Feature Schema

### Unified Predictor List

All 22 features defined in [src/tempo_airnow_no2/config.py](src/tempo_airnow_no2/config.py):

```python
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

print(ACTIVE_PREDICTORS)
# [
#   'tempo_no2', 'tempo_local_max', 'tempo_local_spatial_variance',
#   'blh', 'thermal_inversion_proxy', 'u10', 'v10', 't2m', 'd2m', 'sp', 'tcc',
#   'solar_zenith_angle',
#   'traffic_proximity_index', 'distance_to_major_road_km', 'pop', 'elev',
#   'distance_to_coast_km', 'wc_built',
#   'hour_sin', 'hour_cos', 'day_of_week_sin', 'is_weekend'
# ]
```

**Why Unified Configuration?**
- Ensures train/val/test use identical features
- Enables reproducible model comparison
- Simplifies feature engineering updates

---

## Model Architectures

### GNN-Transformer

```
Input: Temporal + Spatial Context
    ↓
Temporal Branch:
  └─ Transformer (4 heads, 2 layers)     ← Captures time patterns
    ↓
Spatial Branch:
  └─ kNN Graph (k=5 neighbors)           ← Aggregates nearby stations
    ↓
Fusion → MLP Head (128→64→32→1)
    ↓
Output: NO₂ Prediction (ppb)
```

**Characteristics:**
- Multi-head attention over 24-hour sequences
- Spatial similarity weighted by geography
- Fast inference, suitable for operational forecasting

### GNN-Mamba

```
Input: Temporal + Spatial Context
    ↓
Temporal Branch:
  └─ Mamba State-Space Model          ← Efficient long-range dependency
    ↓
Spatial Branch:
  └─ kNN Graph (k=5 neighbors)        ← Aggregates nearby stations
    ↓
Fusion → HistGradientBoosting Head
    ↓
Output: NO₂ Prediction (ppb)
```

**Characteristics:**
- Linear-time complexity for temporal modeling
- Better memory efficiency for long sequences
- Gradient boosting final layer for robustness

---

## Training & Evaluation

### Training Pipeline

```bash
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --max-iter 500 \
  --patience 10 \
  --loss-type mse
```

**Chronological Split (Fixed):**
- **Train**: 2023-07-01 to 2024-05-31 (11 months, ~7,920 hours)
- **Val**: 2024-06-01 to 2024-06-30 (1 month, ~720 hours)
- **Test**: 2024-07-01 to 2024-09-30 (3 months, ~2,160 hours)

**Loss Functions:**
| Type | Formula | Use Case |
|---|---|---|
| `mse` | MSE (default) | Balanced errors |
| `weighted_mse` | 1 + α × (y/mean) | Up-weight high concentrations |
| `huber` | Robust to outliers | Sensitive to spikes |

**Output Artifacts** (→ `outputs/<model>/`):
```json
{
  "training_artifacts.json": {
    "rmse_val": 3.54,
    "r2_val": 0.5926,
    "model_type": "gnn_transformer",
    "feature_schema": [... 22 features ...],
    "feature_columns": [... features actually present in data ...],
    "validation_metrics": { "mae": 2.84, "mape": 0.234 },
  }
}
```

### Evaluation & Visualization

```bash
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer
```

**Generated Plots** (Dark Theme):

| Plot | Description | Filename |
|---|---|---|
| **1_actual_vs_predicted_timeseries_validation.png** | Validation period hourly predictions | 1_* |
| **1_scatter_actual_vs_pred.png** | 2-panel scatter (validation + test) | 1_* |
| **1_residuals_over_time.png** | Hourly residuals with bias annotation | 1_* |
| **2_training_loss_iterations.png** | Train/val loss convergence | 2_* |
| **2_actual_vs_predicted_timeseries_validation.png** | Model-specific training predictions | 2_* |
| **predictor_importance_table.png** | Feature importance with % labels | - |
| **data_sources_table.png** | 8-provider data sources infographic | - |

**Metrics** (→ `evaluation_metrics.json`):
```json
{
  "rmse_val": 3.54,
  "rmse_test": 3.82,
  "r2_val": 0.5926,
  "r2_test": 0.5684,
  "mae_val": 2.84,
  "mae_test": 3.01,
  "predictor_importance": {
    "tempo_no2": 0.185,
    "blh": 0.142,
    "u10": 0.098,
    ...
  }
}
```

---

## API Reference

### Preprocessing Module

```python
from src.tempo_airnow_no2.preprocessing import (
    process_missing_data_and_gaps,
    validate_gap_continuity,
)

# Main entry point
df_processed = process_missing_data_and_gaps(
    df=df_raw,
    timestamp_col="timestamp",
    station_col="site_id",
    target_col="airnow_no2",
    tempo_col="tempo_no2",
    max_gap_hours=3,
)

# Inspect gaps
gap_report = validate_gap_continuity(df_processed, max_allowed_gap_hours=3)
print(f"Short gaps: {len(gap_report['short_gaps'])}")
print(f"Long gaps: {len(gap_report['long_gaps'])}")
```

See [PREPROCESSING_DATASET_GUIDE.md](PREPROCESSING_DATASET_GUIDE.md) for detailed API documentation.

### Dataset Module

```python
from src.tempo_airnow_no2.dataset import TemporalGraphDataset, create_dataloaders

# Single dataset
dataset = TemporalGraphDataset(
    dataframe=df_processed,
    feature_columns=ACTIVE_PREDICTORS,
    sequence_length=24,
    target_column="airnow_no2",
    timestamp_column="timestamp",
    station_column="site_id",
    is_imputed_column="is_target_imputed",
    validate_contiguity=True,
)

print(f"Valid sequences: {len(dataset)}")
stats = dataset.summary_stats()

sample = dataset[0]
# {
#   "X": torch.Tensor([24, 22]),
#   "y": torch.Tensor(),
#   "timestamp": pd.Timestamp,
#   "station": str,
#   "is_imputed": int,
# }

# Batch dataloaders
dataloaders = create_dataloaders(
    train_df=df_train,
    val_df=df_val,
    test_df=df_test,
    feature_columns=ACTIVE_PREDICTORS,
    sequence_length=24,
    batch_size=32,
)
```

### Training Module

```python
from src.tempo_airnow_no2.training import train_model_chronological

artifacts = train_model_chronological(
    modeling_df=df_processed,
    model_family="gnn_transformer",  # or "gnn_mamba"
    model_out="models/gnn_transformer.joblib",
    artifacts_out="outputs/gnn_transformer/training_artifacts.json",
    target_col="airnow_no2",
    timestamp_col="timestamp",
    max_iter=500,
    patience=10,
    loss_type="mse",
)
```

---

## Troubleshooting

### Issue: "No valid samples in dataset"

**Cause**: All lookback windows contain un-imputed NaN targets (gaps > 3 hours).

**Solution**:
```python
from src.tempo_airnow_no2.preprocessing import validate_gap_continuity

gap_report = validate_gap_continuity(df)
print(f"Long gaps: {len(gap_report['long_gaps'])}")

# Increase max_gap_hours threshold
df_processed = process_missing_data_and_gaps(df, max_gap_hours=6)
```

---

### Issue: "Missing TEMPO data reduces signal"

**Cause**: Nighttime and heavy cloud cover leave TEMPO missing.

**Solution**: Use the `tempo_available` flag in loss weighting:
```python
metadata = batch["metadata"]
tempo_mask = torch.tensor(metadata["tempo_available"], dtype=torch.bool)

# Down-weight predictions where TEMPO is missing
loss = criterion(pred, y)
weighted_loss = (loss * tempo_mask.float()).mean()
```

---

### Issue: "Cross-station data leakage"

**Cause**: Features imputed using global statistics.

**Solution**: Preprocessing already handles this (groupby station):
```python
# Verify isolation
df_processed = process_missing_data_and_gaps(df, station_col="site_id")

# Each station's NaNs filled independently
for station, group in df_processed.groupby("site_id"):
    print(f"{station}: {group['is_target_imputed'].sum()} imputed rows")
```

---

### Issue: "Different validation scores on re-run"

**Cause**: Non-deterministic training (shuffled DataLoader).

**Solution**: Set random seeds:
```python
import numpy as np
import torch
import random

np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

# Train deterministically
```

---

## Testing

Run the comprehensive test suite:

```bash
python scripts/test_preprocessing_dataset.py
```

**Output**:
```
================================================================================
PREPROCESSING & DATASET VALIDATION TEST SUITE
================================================================================

✓ Created synthetic data: 336 rows, 2 stations
✓ Imputation: 3 rows interpolated (short gaps)
✓ Missing TEMPO flagged: 4 rows (tempo_available=0)
✓ Dataset: 264/336 valid sequences (hourly-contiguous)
✓ DataLoader: Batches of (32, 24, 10) tensors with metadata
✓ ALL TESTS COMPLETED SUCCESSFULLY
```

---

## Dependencies

See [requirements.txt](requirements.txt):

```
pandas >= 1.5
numpy >= 1.24
torch >= 2.0
scikit-learn >= 1.3
scipy >= 1.10
matplotlib >= 3.6
seaborn >= 0.12
netCDF4 >= 1.6
joblib >= 1.3
```

---

## Performance Metrics

### Baseline Results (as of 2024-09-30)

| Model | Split | RMSE | R² | MAE |
|---|---|---|---|---|
| **GNN-Transformer** | Val | 3.54 ppb | 0.593 | 2.84 ppb |
| **GNN-Transformer** | Test | 3.78 ppb | 0.568 | 3.01 ppb |
| **GNN-Mamba** | Val | 3.27 ppb | 0.653 | 2.61 ppb |
| **GNN-Mamba** | Test | 3.51 ppb | 0.626 | 2.79 ppb |

---

## Contributing

For questions or issues:

1. Check [PREPROCESSING_DATASET_GUIDE.md](PREPROCESSING_DATASET_GUIDE.md) for API details
2. Run test suite: `python scripts/test_preprocessing_dataset.py`
3. Review example notebooks in `src/` docstrings

---

## License

[Add appropriate license]

---

## Citation

If you use this framework, please cite:

```bibtex
@software{tempo_airnow_2024,
  title={TEMPO-AirNow NO₂ Forecasting: Satellite-Informed Hybrid GNNs},
  author={...},
  year={2024},
  url={https://github.com/...}
}
```

---

## Changelog

### v1.1 (2024-09-30)

- ✨ Added `preprocessing.py`: structured missing data handling
- ✨ Added `dataset.py`: gap-aware PyTorch Dataset
- ✨ Unified 22-predictor schema in `config.py`
- ✨ Enhanced evaluation plots (1_* prefix for evaluation, 2_* for training)
- ✨ Standalone data source provenance infographic
- 📚 Added comprehensive API documentation
- ✅ All tests passing

### v1.0 (2024-08-01)

- Initial release: GNN-Transformer and GNN-Mamba models
- Chronological train/val/test split
- Baseline evaluation pipeline
