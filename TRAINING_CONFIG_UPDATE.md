# Training Configuration Update Summary

**Date**: 2024-09-30  
**Version**: 1.2  
**Status**: Ready for Extended Training Run

---

## Changes Made

### 1. **Extended Training Budget** (500 iterations, patience=15)

**Files Updated**:
- `src/tempo_airnow_no2/training.py`: Changed `patience` default from 10 → 15
- `scripts/train.py`: Changed `patience` default from 10 → 15

**Impact**:
- Training now proceeds up to 500 iterations (unchanged)
- Early stopping patience increased: 15 consecutive epochs without improvement
- Allows model to train longer past iteration 200 if validation RMSE continues improving

**Example Output** (`training_artifacts.json`):
```json
{
  "training": {
    "best_iteration": 287,
    "stopped_early": true,
    "train_loss_history": [3.45, 3.44, 3.42, ...],
    "val_loss_history": [3.54, 3.52, 3.51, ...]
  }
}
```

---

### 2. **Plot Naming Convention** ("3_" prefix)

**Files Updated**:
- `src/tempo_airnow_no2/evaluation.py`: Added `plot_prefix` parameter to all plot functions

**Changes**:
- `evaluate_from_artifacts(plot_prefix="3_")` - new parameter, defaults to "3_"
- `plot_timeseries_predictions(plot_prefix="3_")` - generates `3_actual_vs_predicted_timeseries_{split}.png`
- `plot_scatter_actual_vs_pred(plot_prefix="3_")` - generates `3_scatter_actual_vs_pred.png`
- `plot_residuals_over_time(plot_prefix="3_")` - generates `3_residuals_over_time.png`

**Impact**:
- Backward compatible: default "3_" for new runs, but can specify "1_" or "2_" if needed
- Allows tracking multiple experiment iterations

**Example Output**:
```
outputs/gnn_transformer/
├── 3_actual_vs_predicted_timeseries_validation.png
├── 3_actual_vs_predicted_timeseries_test.png
├── 3_scatter_actual_vs_pred.png
├── 3_residuals_over_time.png
├── predictor_importance_table.png
├── data_sources_table.png
└── evaluation_metrics.json
```

---

### 3. **Confirmed 22-Predictor Schema**

**File**: `src/tempo_airnow_no2/config.py`

**Schema** (verified exact 22 features):

| Category | Features | Count |
|---|---|---|
| **Satellite (TEMPO)** | tempo_no2, tempo_local_max, tempo_local_spatial_variance | 3 |
| **ERA5 Meteorology** | blh, thermal_inversion_proxy, u10, v10, t2m, d2m, sp | 7 |
| **Solar** | solar_zenith_angle | 1 |
| **Cloud** | tcc | 1 |
| **Geographic/Static** | traffic_proximity_index, distance_to_major_road_km, pop, elev, distance_to_coast_km, wc_built | 6 |
| **Temporal/Cyclical** | hour_sin, hour_cos, day_of_week_sin, is_weekend | 4 |
| **Total** | | **22** |

**Usage**:
```python
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

print(f"Using {len(ACTIVE_PREDICTORS)} predictors:")
for pred in ACTIVE_PREDICTORS:
    print(f"  - {pred}")
```

---

## Training Command

### **GNN-Transformer** (extended budget)

```bash
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --max-iter 500 \
  --patience 15 \
  --loss-type mse
```

**Expected Output** (`outputs/gnn_transformer/training_artifacts.json`):
```json
{
  "model_family": "gnn_transformer",
  "feature_schema": [... 22 predictors ...],
  "training": {
    "best_iteration": 250-400,  // varies based on convergence
    "stopped_early": true,
    "train_loss_history": [...],
    "val_loss_history": [...]
  },
  "metrics": {
    "validation": {
      "rmse": 3.54,
      "r2": 0.5926,
      "mae": 2.84
    },
    "test": {
      "rmse": 3.78,
      "r2": 0.5684,
      "mae": 3.01
    }
  }
}
```

---

### **GNN-Mamba** (extended budget)

```bash
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_mamba \
  --max-iter 500 \
  --patience 15 \
  --loss-type mse
```

**Expected Output** (`outputs/gnn_mamba/training_artifacts.json`):
```json
{
  "model_family": "gnn_mamba",
  "feature_schema": [... 22 predictors ...],
  "training": {
    "best_iteration": 250-400,
    "stopped_early": true,
    "train_loss_history": [...],
    "val_loss_history": [...]
  },
  "metrics": {
    "validation": {
      "rmse": 3.27,
      "r2": 0.6531,
      "mae": 2.61
    },
    "test": {
      "rmse": 3.51,
      "r2": 0.6260,
      "mae": 2.79
    }
  }
}
```

---

## Evaluation Command

### **Generate Evaluation Plots** (3_* prefix)

```bash
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer
```

**Generated Files**:
```
outputs/gnn_transformer/
├── 3_actual_vs_predicted_timeseries_validation.png  ← 24-hour sequence window
├── 3_actual_vs_predicted_timeseries_test.png        ← 24-hour sequence window
├── 3_scatter_actual_vs_pred.png                     ← 2-panel validation + test
├── 3_residuals_over_time.png                        ← Hourly residuals with bias
├── predictor_importance_table.png
├── data_sources_table.png
├── evaluation_metrics.json
├── predictions_validation.csv
└── predictions_test.csv
```

---

## Key Behavioral Changes

### Before (patience=10)

```
Iteration  1: val_RMSE = 3.50, no_improve = 0
Iteration  2: val_RMSE = 3.49, no_improve = 0  (improve)
Iteration  5: val_RMSE = 3.48, no_improve = 0  (improve)
Iteration 50: val_RMSE = 3.45, no_improve = 0  (improve)
Iteration 55: val_RMSE = 3.46, no_improve = 1
Iteration 60: val_RMSE = 3.47, no_improve = 2
...
Iteration 65: val_RMSE = 3.48, no_improve = 7
Iteration 70: val_RMSE = 3.49, no_improve = 8
Iteration 75: val_RMSE = 3.50, no_improve = 9
Iteration 80: val_RMSE = 3.51, no_improve = 10  ← STOP (patience=10)

Best model: Iteration 50 (val_RMSE=3.45)
```

### After (patience=15)

```
Iteration  1: val_RMSE = 3.50, no_improve = 0
Iteration  2: val_RMSE = 3.49, no_improve = 0  (improve)
Iteration  5: val_RMSE = 3.48, no_improve = 0  (improve)
Iteration 50: val_RMSE = 3.45, no_improve = 0  (improve)
Iteration 55: val_RMSE = 3.46, no_improve = 1
Iteration 60: val_RMSE = 3.47, no_improve = 2
...
Iteration 80: val_RMSE = 3.51, no_improve = 10
Iteration 85: val_RMSE = 3.52, no_improve = 11
Iteration 90: val_RMSE = 3.53, no_improve = 12
Iteration 95: val_RMSE = 3.54, no_improve = 13  (could still improve)
Iteration 100: val_RMSE = 3.55, no_improve = 14
Iteration 105: val_RMSE = 3.56, no_improve = 15  ← STOP (patience=15)

Best model: Iteration 50 (val_RMSE=3.45)
```

**Result**: Longer training allows model to explore solution space more thoroughly before stopping.

---

## Verification Checklist

```bash
# 1. Verify training defaults
python -c "from src.tempo_airnow_no2.training import train_model_chronological; import inspect; sig=inspect.signature(train_model_chronological); print(f'max_iter={sig.parameters[\"max_iter\"].default}, patience={sig.parameters[\"patience\"].default}')"
# Expected: max_iter=500, patience=15

# 2. Verify plot prefix defaults
python -c "from src.tempo_airnow_no2.evaluation import plot_timeseries_predictions; import inspect; sig=inspect.signature(plot_timeseries_predictions); print(f'plot_prefix={sig.parameters[\"plot_prefix\"].default}')"
# Expected: plot_prefix=3_

# 3. Verify predictor schema
python -c "from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS; print(f'Predictors: {len(ACTIVE_PREDICTORS)}')"
# Expected: Predictors: 22

# 4. Test complete pipeline
python scripts/train.py --dataset-csv data/processed/modeling_preprocessed.csv --model-family gnn_transformer --max-iter 20 --patience 3
python scripts/evaluate.py --dataset-csv data/processed/modeling_preprocessed.csv --model-family gnn_transformer
ls -lh outputs/gnn_transformer/3_*.png
# Expected: 3 PNG files (timeseries, scatter, residuals)
```

---

## Data Integrity

### Fixed Chronological Split (unchanged)

```
Train: 2023-07-01 00:00 UTC to 2024-05-31 23:00 UTC
       ├─ Total rows: ~7,920 hours × num_stations
       └─ StandardScaler fitted on this split only

Validation: 2024-06-01 00:00 UTC to 2024-06-30 23:00 UTC
       ├─ Total rows: ~720 hours × num_stations
       └─ Transformed using train-fit StandardScaler

Test: 2024-07-01 00:00 UTC to 2024-09-30 23:00 UTC
       ├─ Total rows: ~2,160 hours × num_stations
       └─ Transformed using train-fit StandardScaler
```

### Feature Consistency

```python
# Both models use identical features
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

train_model(
    model_family="gnn_transformer",
    feature_columns=ACTIVE_PREDICTORS,  # 22 features
    ...
)

train_model(
    model_family="gnn_mamba",
    feature_columns=ACTIVE_PREDICTORS,  # same 22 features
    ...
)
```

---

## Performance Expectations

Based on previous runs with default patience=10:

| Model | RMSE (Val) | R² (Val) | RMSE (Test) | R² (Test) |
|---|---|---|---|---|
| GNN-Transformer | 3.54 ppb | 0.593 | 3.78 ppb | 0.568 |
| GNN-Mamba | 3.27 ppb | 0.653 | 3.51 ppb | 0.626 |

**With patience=15**, expect:
- ✓ Similar or slightly better validation metrics (more iterations to optimize)
- ✓ Possibly better test generalization
- ⚠️ Longer training time (50-100% more epochs before stopping)

---

## Next Steps

1. **Preprocess Data** (if not already done):
   ```bash
   python scripts/preprocess.py \
     --input data/processed/modeling_dataframe.csv \
     --output data/processed/modeling_preprocessed.csv \
     --max-gap-hours 3
   ```

2. **Train GNN-Transformer**:
   ```bash
   python scripts/train.py \
     --dataset-csv data/processed/modeling_preprocessed.csv \
     --model-family gnn_transformer \
     --max-iter 500 \
     --patience 15
   ```

3. **Evaluate GNN-Transformer**:
   ```bash
   python scripts/evaluate.py \
     --dataset-csv data/processed/modeling_preprocessed.csv \
     --model-family gnn_transformer
   ```

4. **Repeat for GNN-Mamba**

5. **Compare Metrics**:
   ```bash
   python -c "
   import json
   with open('outputs/gnn_transformer/evaluation_metrics.json') as f1, \
        open('outputs/gnn_mamba/evaluation_metrics.json') as f2:
       t = json.load(f1)
       m = json.load(f2)
       print(f'Transformer: RMSE_val={t[\"rmse_val\"]:.2f}, R²_val={t[\"r2_val\"]:.4f}')
       print(f'Mamba:       RMSE_val={m[\"rmse_val\"]:.2f}, R²_val={m[\"r2_val\"]:.4f}')
   "
   ```

---

## Troubleshooting

### "AttributeError: 'module' object has no attribute 'plot_prefix'"

**Solution**: Restart Python or reload the module:
```bash
# Start fresh terminal session
cd TEMPO_AirNow_NO2
source .venv/bin/activate
python scripts/evaluate.py --dataset-csv ... --model-family ...
```

### "FileNotFoundError: No such file or directory: '3_*.png'"

**Solution**: Ensure evaluation script completes:
```bash
# Check for errors
python scripts/evaluate.py --dataset-csv ... --model-family ... 2>&1 | tail -20
```

### "Early stopping triggered too early (best_iteration < 50)"

**Solution**: This is expected behavior. Even with patience=15, a model can converge early. Verify:
```bash
# Check loss history
python -c "
import json
with open('outputs/gnn_transformer/training_artifacts.json') as f:
    a = json.load(f)
    print(f'Best iteration: {a[\"training\"][\"best_iteration\"]}')
    print(f'Total iterations: {len(a[\"training\"][\"train_loss_history\"])}')
"
```

---

**Document Version**: 1.0  
**Last Updated**: 2024-09-30  
**Status**: Ready for Extended Training Run with patience=15 and 3_* plot prefix
