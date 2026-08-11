# Quick Reference Guide

Fast lookup for common tasks in TEMPO-AirNow forecasting.

---

## Installation & Setup

```bash
# Install
cd TEMPO_AirNow_NO2
pip install -r requirements.txt

# Verify
python -c "from src.tempo_airnow_no2 import config; print(f'✓ {len(config.ACTIVE_PREDICTORS)} predictors loaded')"
```

---

## Data Pipeline Commands

### Load & Align TEMPO + AirNow

```bash
python scripts/load_data.py \
  --tempo-root data/raw/TEMPO_NO2_L3_V03 \
  --airnow-root data/raw/AirNow \
  --output-csv data/processed/modeling_dataframe.csv
```

### Preprocess (Gap Handling)

```bash
# Default: 3-hour gap threshold
python scripts/preprocess.py \
  --input data/processed/modeling_dataframe.csv \
  --output data/processed/modeling_preprocessed.csv

# Custom: 6-hour threshold
python scripts/preprocess.py \
  --input data/processed/modeling_dataframe.csv \
  --output data/processed/modeling_preprocessed.csv \
  --max-gap-hours 6
```

---

## Training Commands

### Train Single Model

```bash
# GNN-Transformer
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer

# GNN-Mamba
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_mamba
```

### Train with Options

```bash
# Custom iterations + early stopping
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --max-iter 1000 \
  --patience 15

# Custom loss function
python scripts/train.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer \
  --loss-type weighted_mse \
  --alpha 1.0
```

### Train Both Models

```bash
for model in gnn_transformer gnn_mamba; do
  python scripts/train.py \
    --dataset-csv data/processed/modeling_preprocessed.csv \
    --model-family $model
done
```

---

## Evaluation Commands

### Evaluate Single Model

```bash
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_preprocessed.csv \
  --model-family gnn_transformer
```

### View Metrics

```bash
# Print to console
python -c "
import json
with open('outputs/gnn_transformer/evaluation_metrics.json') as f:
    m = json.load(f)
    print(f\"RMSE (Val): {m['rmse_val']:.2f} ppb\")
    print(f\"R² (Val): {m['r2_val']:.4f}\")
    print(f\"RMSE (Test): {m['rmse_test']:.2f} ppb\")
    print(f\"R² (Test): {m['r2_test']:.4f}\")
"
```

### Compare Models

```bash
python << 'EOF'
import json
import pandas as pd

models = ['gnn_transformer', 'gnn_mamba']
results = []

for model in models:
    with open(f'outputs/{model}/evaluation_metrics.json') as f:
        m = json.load(f)
    results.append({
        'Model': model,
        'RMSE_Val': f"{m['rmse_val']:.2f}",
        'R2_Val': f"{m['r2_val']:.4f}",
        'RMSE_Test': f"{m['rmse_test']:.2f}",
        'R2_Test': f"{m['r2_test']:.4f}",
    })

print(pd.DataFrame(results).to_string(index=False))
EOF
```

---

## Preprocessing (Python API)

### Load & Process Data

```python
import pandas as pd
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps

# Load raw data
df_raw = pd.read_csv("data/processed/modeling_dataframe.csv")

# Preprocess
df_processed = process_missing_data_and_gaps(
    df_raw,
    station_col="site_id",
    max_gap_hours=3,
)

# Check imputation
print(f"Imputed rows: {df_processed['is_target_imputed'].sum()}")
print(f"Missing TEMPO rows: {(df_processed['tempo_available'] == 0).sum()}")
```

### Validate Gaps

```python
from src.tempo_airnow_no2.preprocessing import validate_gap_continuity

gap_report = validate_gap_continuity(df_processed, max_allowed_gap_hours=3)
print(f"Short gaps: {len(gap_report['short_gaps'])}")
print(f"Long gaps: {len(gap_report['long_gaps'])}")
```

---

## Dataset (Python API)

### Create Dataset

```python
from src.tempo_airnow_no2.dataset import TemporalGraphDataset
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

dataset = TemporalGraphDataset(
    dataframe=df_processed,
    feature_columns=ACTIVE_PREDICTORS,
    sequence_length=24,
    validate_contiguity=True,
)

print(f"Valid sequences: {len(dataset)}")
print(dataset.summary_stats())
```

### Get Sample

```python
sample = dataset[0]
print(f"X shape: {sample['X'].shape}")     # (24, 22)
print(f"y value: {sample['y'].item()}")
print(f"timestamp: {sample['timestamp']}")
print(f"is_imputed: {sample['is_imputed']}")
```

### Create DataLoaders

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

# Iterate
for batch in dataloaders["train"]:
    X = batch["X"]              # (32, 24, 22)
    y = batch["y"]              # (32,)
    metadata = batch["metadata"]
    # ... training step ...
    break
```

---

## Predictors (Feature List)

```python
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

print(f"Total predictors: {len(ACTIVE_PREDICTORS)}")
for i, pred in enumerate(ACTIVE_PREDICTORS, 1):
    print(f"{i:2d}. {pred}")
```

**Output:**
```
Total predictors: 22
 1. tempo_no2
 2. tempo_local_max
 3. tempo_local_spatial_variance
 4. blh
 5. thermal_inversion_proxy
 6. u10
 7. v10
 8. t2m
 9. d2m
10. sp
11. solar_zenith_angle
12. tcc
13. traffic_proximity_index
14. distance_to_major_road_km
15. pop
16. elev
17. distance_to_coast_km
18. wc_built
19. hour_sin
20. hour_cos
21. day_of_week_sin
22. is_weekend
```

---

## File Locations

| File | Purpose |
|---|---|
| `data/processed/modeling_dataframe.csv` | Raw aligned data |
| `data/processed/modeling_preprocessed.csv` | Gap-imputed data |
| `models/gnn_transformer.joblib` | Trained model |
| `outputs/gnn_transformer/training_artifacts.json` | Training metrics |
| `outputs/gnn_transformer/evaluation_metrics.json` | Test metrics |
| `outputs/gnn_transformer/1_*.png` | Evaluation plots |
| `outputs/gnn_transformer/2_*.png` | Training plots |

---

## Troubleshooting

### "No module named 'src'"

**Solution**:
```bash
cd /mnt/data3/isybelle1118/TEMPO_AirNow_NO2
# then run scripts
```

### "CUDA out of memory"

**Solution** (reduce batch size):
```bash
# In scripts/train.py or your code:
batch_size = 16  # was 32
```

### "Dataset too small"

**Solution** (increase gap threshold):
```bash
python scripts/preprocess.py \
  --input data/processed/modeling_dataframe.csv \
  --output data/processed/modeling_preprocessed.csv \
  --max-gap-hours 6  # was 3
```

### "Different results on re-run"

**Solution** (set random seeds):
```python
import numpy as np
import torch
import random

seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)
```

---

## Common Plots

| File | What It Shows |
|---|---|
| `1_actual_vs_predicted_timeseries_validation.png` | Predictions vs observations (validation) |
| `1_scatter_actual_vs_pred.png` | Scatter: truth vs predictions (val + test) |
| `1_residuals_over_time.png` | Residuals + bias over time |
| `2_training_loss_iterations.png` | Loss convergence (train + val) |
| `1_data_sources_provenance.png` | Data source infographic |

---

## Performance Benchmarks

### Baseline Results

| Model | RMSE (Val) | R² (Val) | RMSE (Test) | R² (Test) |
|---|---|---|---|---|
| GNN-Transformer | 3.54 ppb | 0.593 | 3.78 ppb | 0.568 |
| GNN-Mamba | 3.27 ppb | 0.653 | 3.51 ppb | 0.626 |

### Training Time

| Model | GPU Time | CPU Time |
|---|---|---|
| GNN-Transformer | ~2 min | ~30 min |
| GNN-Mamba | ~1.5 min | ~20 min |

---

## Test Suite

```bash
# Run all tests
python scripts/test_preprocessing_dataset.py

# Expected output:
# ✓ Preprocessing: gap handling, imputation flags
# ✓ Dataset: 264/336 valid sequences
# ✓ DataLoader: batch structure correct
# ✓ ALL TESTS COMPLETED SUCCESSFULLY
```

---

## Resources

- **API Docs**: [PREPROCESSING_DATASET_GUIDE.md](PREPROCESSING_DATASET_GUIDE.md)
- **Full Workflow**: [COMPLETE_WORKFLOW_GUIDE.md](COMPLETE_WORKFLOW_GUIDE.md)
- **Project Overview**: [README_COMPREHENSIVE.md](README_COMPREHENSIVE.md)

---

## One-Liner Commands

```bash
# Load data
python scripts/load_data.py --tempo-root data/raw/TEMPO_NO2_L3_V03 --airnow-root data/raw/AirNow --output-csv data/processed/modeling_dataframe.csv && echo "✓ Data loaded"

# Preprocess
python scripts/preprocess.py --input data/processed/modeling_dataframe.csv --output data/processed/modeling_preprocessed.csv && echo "✓ Preprocessed"

# Train both models
for m in gnn_transformer gnn_mamba; do python scripts/train.py --dataset-csv data/processed/modeling_preprocessed.csv --model-family $m && echo "✓ $m trained"; done

# Evaluate both models
for m in gnn_transformer gnn_mamba; do python scripts/evaluate.py --dataset-csv data/processed/modeling_preprocessed.csv --model-family $m && echo "✓ $m evaluated"; done

# List outputs
find outputs -name "*.png" -o -name "*.json" | head -20

# View model comparison
python -c "import json; m1=json.load(open('outputs/gnn_transformer/evaluation_metrics.json')); m2=json.load(open('outputs/gnn_mamba/evaluation_metrics.json')); print(f'GNN-T: RMSE={m1[\"rmse_test\"]:.2f}, R²={m1[\"r2_test\"]:.4f}'); print(f'GNN-M: RMSE={m2[\"rmse_test\"]:.2f}, R²={m2[\"r2_test\"]:.4f}')"
```

---

**Last Updated**: 2024-09-30  
**Version**: 1.1
