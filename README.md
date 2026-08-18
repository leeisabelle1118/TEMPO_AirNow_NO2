# TEMPO_AirNow_NO2: Satellite-Informed Air Quality Forecasting

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)

A framework for predicting ground-level NO₂ concentrations from NASA TEMPO satellite data using hybrid Graph Neural Networks (GNN) with transformer and state-space components, plus ARIMA and pure sequence-model baselines for comparison.

**Key Features:**
- ✅ Structured missing data handling with configurable gap thresholds
- ✅ TEMPO satellite availability flagging (nighttime/cloud-aware)
- ✅ Gap-aware temporal sequence generation for GNNs
- ✅ Hybrid architectures: GNN-Transformer + GNN-Mamba (sklearn-style) and GNN-Temporal Transformer/Mamba (native PyTorch sequence models)
- ✅ Per-station ARIMAX baseline (TEMPO + calendar exogenous regressors)
- ✅ Chronological train/val/test split with strict integrity
- ✅ 27-predictor schema with unified feature configuration (see [Configuration & Feature Schema](#configuration--feature-schema))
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
python -c "
import pandas as pd
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps

df = pd.read_csv('data/processed/modeling_dataframe.csv')
process_missing_data_and_gaps(df, station_col='site_id', max_gap_hours=3).to_csv(
    'data/processed/modeling_preprocessed.csv', index=False
)
"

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

There is no standalone `preprocess.py` CLI script — preprocessing is invoked directly through the `tempo_airnow_no2.preprocessing` module, as shown above.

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
│   ├── gnn_transformer/gnn_transformer.joblib
│   ├── gnn_mamba/gnn_mamba.joblib
│   ├── gnn_transformer_temporal/, gnn_mamba_temporal/   (+ _gpu run variants)
│   └── arima/arima.joblib
│
├── outputs/
│   ├── 1_data_sources_provenance.png       (data source infographic)
│   ├── gnn_transformer/, gnn_mamba/                     (sklearn-pipeline results)
│   ├── gnn_transformer_temporal/, gnn_mamba_temporal/   (sequence-model results, + _gpu variants)
│   ├── arima/                                           (ARIMAX baseline results)
│   ├── runs/tier1_baseline_*/, tier2_core15_*/, tier3_core15_ar_daily/  (ablation runs)
│   ├── results/, figures/, diagnostics/
│   └── trials_log.json
│
├── logs/                          (training run logs, organized per pipeline)
│
├── scripts/
│   ├── load_data.py                       (align TEMPO + AirNow)
│   ├── train.py                           (train GNN-Transformer / GNN-Mamba, sklearn pipeline)
│   ├── train_gnn_temporal.py              (train GNN-Temporal Transformer/Mamba sequence models)
│   ├── train_arima.py                     (per-station ARIMAX baseline)
│   ├── train_ablation.py                  (3-tier / 2-target ablation runner)
│   ├── evaluate.py                        (evaluate + plots)
│   ├── generate_datasource_diagram.py     (data source visualization)
│   ├── generate_predictor_tiers_figure.py
│   ├── generate_prediction_gifs.py
│   ├── render_results_table.py
│   ├── smoke_test_gnn_temporal.py         (synthetic shape-check for sequence models)
│   └── test_preprocessing_dataset.py      (preprocessing/dataset test suite)
│
├── src/
│   └── tempo_airnow_no2/
│       ├── __init__.py
│       ├── baseline.py                    (legacy baseline)
│       ├── config.py                      (27-predictor schema)
│       ├── data_loading.py                (TEMPO/AirNow loaders)
│       ├── dataset.py                     (PyTorch Dataset)
│       ├── evaluation.py                  (metrics + plots)
│       ├── features.py                    (feature engineering)
│       ├── model_families.py              (arch definitions)
│       ├── graph_utils.py                 (kNN graph for sequence models)
│       ├── panel_data.py
│       ├── preprocessing.py               (gap handling)
│       ├── sequence_dataset.py            (gap-aware lookback sequences)
│       ├── splits.py                      (chronological split)
│       ├── training.py                    (sklearn-pipeline training loop)
│       ├── train_sequence.py              (sequence-model training loop)
│       └── models/
│           ├── gnn_transformer.py         (Transformer GNN, sklearn-style)
│           ├── gnn_mamba.py               (Mamba GNN, sklearn-style)
│           ├── gnn_temporal.py            (GNN + Transformer/Mamba sequence model)
│           ├── temporal_heads.py
│           ├── shared_graph.py            (kNN spatial aggregation)
│           ├── shared_sequence.py         (temporal lookback)
│           └── arima.py                   (per-station SARIMAX baseline)
│
├── docs/
│   ├── QUICK_REFERENCE.md
│   ├── COMPLETE_WORKFLOW_GUIDE.md
│   ├── PREPROCESSING_DATASET_GUIDE.md      (detailed API docs)
│   └── reports/
│       └── TEMPO_AirNow_NO2_Benchmark_Report.pptx
│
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

**Output Columns**: 27 features in `ACTIVE_PREDICTORS` — see [Configuration & Feature Schema](#configuration--feature-schema) below for the full per-feature breakdown (what each one is and how it's computed/merged in).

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

All 27 features defined in [src/tempo_airnow_no2/config.py](src/tempo_airnow_no2/config.py). Below is what each one physically represents and exactly how it gets computed and attached to each row — not just the column name.

**Why Unified Configuration?**
- Ensures train/val/test use identical features
- Enables reproducible model comparison
- Simplifies feature engineering updates

### Satellite (TEMPO) — 6 features

| Feature | What it is | How it's added |
|---|---|---|
| `tempo_no2` | TEMPO satellite NO₂ tropospheric column | For each AirNow station's lat/lon, find the **nearest TEMPO grid pixel** (nearest-neighbor match, no interpolation) in every scan file, keep only QA-flag==0 pixels with positive values, then match each TEMPO scan to the **nearest-in-time** AirNow reading within a 2-hour tolerance (`merge_asof`). |
| `tempo_no2_lag_1` | TEMPO value 1 reading before this one | Computed **per-station** (grouped so no cross-station leakage), purely from past values — shift(1) on the aligned `tempo_no2` series. |
| `tempo_no2_lag_3` | TEMPO value 3 readings before | Same, shift(3). |
| `tempo_no2_roll_mean_3` | Rolling mean of the last 3 TEMPO readings | Rolling window over past values only (causal, no look-ahead). |
| `tempo_no2_roll_std_3` | Rolling std-dev of the last 3 readings | Same rolling window, std instead of mean — a local volatility/spike indicator. |
| `tempo_no2_delta_prev` | Change from the previous reading | Simple first difference, per-station. |

### Calendar / temporal — 7 features

| Feature | What it is | How it's added |
|---|---|---|
| `latitude`, `longitude` | The **AirNow station's own** coordinates (not TEMPO's) | Carried straight through from AirNow station metadata after alignment. |
| `hour_of_day`, `day_of_week`, `month`, `season` | Raw calendar components of the observation timestamp | Pure arithmetic on the timestamp — no external data. |
| `is_weekend` | Binary Sat/Sun flag | Derived from `day_of_week`. |
| `doy_sin`, `doy_cos` | Sine/cosine encoding of day-of-year | Cyclical encoding so Dec 31 and Jan 1 are numerically adjacent instead of far apart. |

### MERRA-2 meteorology — 4 features

| Feature | What it is | How it's added | Coverage |
|---|---|---|---|
| `sp` | Surface pressure (Pa) | Genuine surface-level field (`PS` variable) in the MERRA-2 `M2I3NPASM` product, read at the nearest grid cell, merged to the nearest 3-hourly reading within 90 min | 0% null — full coverage |
| `u_1000hpa`, `v_1000hpa`, `t_1000hpa` | Wind (E-W, N-S) and temperature at the **1000 hPa pressure level** | Same product, but this is a **pressure-level proxy**, not a true 10m-wind/2m-temp diagnostic — nearest available level to the surface | ~87% null — many stations sit physically above the 1000 hPa level (it's literally underground there), so it's masked |

### ERA5 meteorology, broad coverage — 2 features

| Feature | What it is | How it's added | Coverage |
|---|---|---|---|
| `d2m` | 2m dewpoint temperature (K) | Genuine ERA5 surface diagnostic, nearest grid cell from a western-US-wide hourly file, merged within 30 min | ~22% null |
| `tcc` | Total cloud cover (0-1 fraction) | Same file/mechanism | ~22% null |

### ERA5 meteorology, California-only — 4 features

| Feature | What it is | How it's added | Coverage |
|---|---|---|---|
| `u10`, `v10` | True 10m wind components (m/s) | Genuine ERA5 surface diagnostic (not a pressure-level proxy), nearest grid cell, monthly files | ~58% null |
| `t2m` | True 2m temperature (K) | Same | ~58% null |
| `blh` | Boundary layer height (m) | Same | ~58% null |

The source grid only spans California, so stations outside that box get `NaN` outright rather than being snapped to a wrong nearest-edge value — 122 of 197 stations excluded.

### Static infrastructure — 2 features

| Feature | What it is | How it's added | Coverage |
|---|---|---|---|
| `road_density` | GRIP4 global road density (m/km²) | **Not time-varying** — one value per station, nearest cell on a global ~9km raster, simple per-station join (no timestamp matching needed) | 0% null — full global coverage |
| `traffic_aadt` | Caltrans Annual Average Daily Traffic (log1p-scaled) | Also static; busiest nearby highway's traffic volume, rasterized to 1km by the source project | ~58% null — Caltrans is California-only at the source |

**Not predictors**, but present in `modeling_dataframe.csv`: `timestamp`, `station_id`/`site_id` (identity, not fed to the model), and `airnow_no2` (the **target**, ground-truth NO₂ from the station itself).

```python
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

print(ACTIVE_PREDICTORS)
# ['tempo_no2', 'tempo_no2_lag_1', 'tempo_no2_lag_3', 'tempo_no2_roll_mean_3',
#  'tempo_no2_roll_std_3', 'tempo_no2_delta_prev', 'latitude', 'longitude',
#  'hour_of_day', 'day_of_week', 'is_weekend', 'month', 'season', 'doy_sin', 'doy_cos',
#  'sp', 'u_1000hpa', 'v_1000hpa', 't_1000hpa', 'd2m', 'tcc', 'u10', 'v10', 't2m', 'blh',
#  'road_density', 'traffic_aadt']
```

---

## Model Architectures

### GNN-Transformer / GNN-Mamba (sklearn pipeline — `scripts/train.py`)

```
Input: Temporal + Spatial Context
    ↓
Temporal Branch:
  └─ Transformer (4 heads, 2 layers)  or  Mamba State-Space Model
    ↓
Spatial Branch:
  └─ kNN Graph (k=5 neighbors)           ← Aggregates nearby stations
    ↓
Fusion → MLP Head (128→64→32→1)  [transformer]  or  HistGradientBoosting Head  [mamba]
    ↓
Output: NO₂ Prediction (ppb)
```

### GNN-Temporal Transformer / Mamba (native sequence model — `scripts/train_gnn_temporal.py`)

Trains `tempo_airnow_no2.models.gnn_temporal.GraphTemporalNet` end-to-end in PyTorch: a
learned-GCN spatial layer (`models/shared_graph.py`) feeding a Transformer or Mamba temporal
head (`models/temporal_heads.py`), as opposed to the sklearn pipeline's fixed kNN graph +
separately-fit head. Uses the same feature schema and strict chronological split windows as
`scripts/train.py` so results are directly comparable.

### ARIMAX Baseline (`scripts/train_arima.py`)

One `SARIMAX(order)` fit per station, `airnow_no2` as the endogenous series, `tempo_no2` plus
calendar columns (`hour_of_day`, `day_of_week`, `is_weekend`, `month`, `season`, `doy_sin`,
`doy_cos`) as exogenous regressors. Kept deliberately separate from the GNN model families —
no spatial graph, no engineered lag/meteorology features.

### Ablation Runner (`scripts/train_ablation.py`)

3-tier / 2-target ablation over the GNN-Mamba Temporal architecture: predictor set
(TEMPO-only vs. the full 15/22-feature core) crossed with prediction target (1-hour-ahead
vs. next-day mean), to isolate the effect of the feature set rather than the model. Results
land in `outputs/runs/tier{1,2,3}_*`.

---

## Training & Evaluation

### Training Pipeline

```bash
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --max-iter 500 \
  --patience 15 \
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
    "feature_schema": [... 27 features ...],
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

| Plot | Description | Filename prefix |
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

See [docs/PREPROCESSING_DATASET_GUIDE.md](docs/PREPROCESSING_DATASET_GUIDE.md) for detailed API documentation.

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
    model_out="models/gnn_transformer/gnn_transformer.joblib",
    artifacts_out="outputs/gnn_transformer/training_artifacts.json",
    target_col="airnow_no2",
    timestamp_col="timestamp",
    max_iter=500,
    patience=15,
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

## Further Documentation

- [docs/QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md) — command cheat sheet
- [docs/COMPLETE_WORKFLOW_GUIDE.md](docs/COMPLETE_WORKFLOW_GUIDE.md) — full walkthrough with examples
- [docs/PREPROCESSING_DATASET_GUIDE.md](docs/PREPROCESSING_DATASET_GUIDE.md) — preprocessing/dataset API reference

---

## License

[Add appropriate license]
