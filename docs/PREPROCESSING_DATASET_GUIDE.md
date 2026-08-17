# Structured Missing Data Imputation & Gap-Aware Sequence Generation

## Overview

This implementation provides two production-ready modules for handling missing data in temporal air quality forecasting:

1. **`preprocessing.py`**: Reindexes station time-series to continuous hourly grids, flags TEMPO satellite availability, and imputes short gaps (<= 3 hours) while preserving long-gap NaNs.

2. **`dataset.py`**: PyTorch Dataset class (`TemporalGraphDataset`) that generates gap-aware temporal lookback sequences, ensuring no sequence spans un-imputed outages or crosses split boundaries.

---

## Module: `src/tempo_airnow_no2/preprocessing.py`

### Key Functions

#### `process_missing_data_and_gaps(df, ...)`

**Purpose**: Main entry point for missing data processing.

**Key Operations** (per station):
1. **Hourly Reindexing**: Converts sparse timestamps to continuous hourly grid using `pd.date_range()`.
2. **TEMPO Availability Flagging**: Records original TEMPO presence before imputation (`tempo_available=1/0`).
3. **Short-Gap Imputation (<= 3 hours)**:
   - Linear interpolation of `airnow_no2` (target) and ERA5 meteorology features.
   - Sets `is_target_imputed=1` for interpolated rows, `0` for observed.
4. **Long-Gap Handling (> 3 hours)**:
   - `airnow_no2` left as NaN (prevents sequence generation across outages).
   - `tempo_no2` filled with 0.0 (flagged by `tempo_available=0`).
5. **Remaining NaN Handling**: Column medians used for other features.

**Signature**:
```python
def process_missing_data_and_gaps(
    df: pd.DataFrame,
    timestamp_col: str = DEFAULT_TIME_COL,            # 'timestamp'
    station_col: str = "site_id",                     # Station groupby column
    target_col: str = DEFAULT_TARGET_COL,             # 'airnow_no2'
    tempo_col: str = DEFAULT_TEMPO_COL,               # 'tempo_no2'
    max_gap_hours: int = MAX_INTERPOLABLE_GAP_HOURS,  # 3
) -> pd.DataFrame:
```

**Returns**:
- DataFrame with two new columns:
  - `is_target_imputed`: 1 if airnow_no2 was linearly interpolated, 0 if observed
  - `tempo_available`: 1 if tempo_no2 was originally non-missing, 0 otherwise

**Example**:
```python
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps

# Load raw modeling data
df_raw = pd.read_csv("modeling_data.csv")

# Apply preprocessing
df_processed = process_missing_data_and_gaps(
    df_raw,
    station_col="site_id",
    max_gap_hours=3
)

# Result: df_processed has is_target_imputed and tempo_available columns
print(df_processed[["airnow_no2", "is_target_imputed", "tempo_no2", "tempo_available"]].head())
```

---

#### `validate_gap_continuity(df, ...)`

**Purpose**: Inspect gap distribution in the target column.

**Returns**:
```python
{
    "short_gaps": [(start_idx, end_idx), ...],  # Gaps <= max_allowed_gap_hours
    "long_gaps": [(start_idx, end_idx), ...]    # Gaps > max_allowed_gap_hours
}
```

**Example**:
```python
from src.tempo_airnow_no2.preprocessing import validate_gap_continuity

gap_report = validate_gap_continuity(df_processed, max_allowed_gap_hours=3)
print(f"Short gaps: {len(gap_report['short_gaps'])}")
print(f"Long gaps: {len(gap_report['long_gaps'])}")
```

---

### Configuration

**ERA5 Interpolable Features** (defined in preprocessing.py):
```python
ERA5_INTERPOLABLE_FEATURES = [
    "blh",                      # Boundary layer height
    "thermal_inversion_proxy",  # Proxy for thermal inversion strength
    "u10", "v10",               # 10m wind components
    "t2m", "d2m",               # 2m temperature, dew point
    "sp",                        # Surface pressure
    "tcc",                       # Total cloud cover
]
```

**Maximum Interpolable Gap**:
```python
MAX_INTERPOLABLE_GAP_HOURS = 3
```

---

## Module: `src/tempo_airnow_no2/dataset.py`

### Class: `TemporalGraphDataset`

**Purpose**: PyTorch Dataset generating gap-aware temporal lookback sequences.

**Constraints Enforced**:
1. **Hourly Contiguity**: All T time steps in sequence must have hourly diff == 1 hour.
2. **No Un-imputed Gaps**: No NaN target values unless explicitly marked as imputed.
3. **Gap-Aware Skip Logic**: Sequences spanning long outages are automatically skipped.

**Initialization**:
```python
from src.tempo_airnow_no2.dataset import TemporalGraphDataset

dataset = TemporalGraphDataset(
    dataframe=df_processed,
    feature_columns=[
        "airnow_no2", "tempo_no2", "blh", "u10", "v10", 
        "t2m", "d2m", "sp", "tcc", "thermal_inversion_proxy"
    ],
    sequence_length=24,           # 24-hour lookback window
    target_column="airnow_no2",
    timestamp_column="timestamp",
    station_column="site_id",
    is_imputed_column="is_target_imputed",
    validate_contiguity=True,     # Enforce hourly continuity
)
```

**Sample Access**:
```python
sample = dataset[0]
# Returns dict:
# {
#     "X": torch.Tensor([24, 10]),           # (sequence_length, num_features)
#     "y": torch.Tensor(),                    # scalar target value
#     "timestamp": pd.Timestamp,              # target time
#     "station": str,                         # station identifier
#     "is_imputed": int,                      # 0/1 imputation flag
# }
```

**Methods**:
- `__len__()`: Number of valid samples
- `__getitem__(idx)`: Retrieve sample by index
- `get_collate_fn()`: Returns batch collate function for DataLoader
- `summary_stats()`: Print dataset statistics

**Example**:
```python
from torch.utils.data import DataLoader

dataset = TemporalGraphDataset(df_processed, feature_columns, sequence_length=24)
print(f"Valid samples: {len(dataset)}")
print(dataset.summary_stats())

# Create DataLoader
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=dataset.get_collate_fn(),
)

# Iterate
for batch in loader:
    X = batch["X"]              # (batch_size, 24, 10)
    y = batch["y"]              # (batch_size,)
    metadata = batch["metadata"]  # timestamps, stations, is_imputed flags
    # ... train step ...
```

---

### Helper Function: `create_dataloaders(...)`

**Purpose**: Convenience function to create train/val/test DataLoaders from split dataframes.

**Signature**:
```python
def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int = 24,
    batch_size: int = 32,
    num_workers: int = 0,
    target_column: str = DEFAULT_TARGET_COL,
    timestamp_column: str = DEFAULT_TIME_COL,
    station_column: str = DEFAULT_STATION_COL,
    is_imputed_column: str = "is_target_imputed",
) -> dict[str, torch.utils.data.DataLoader]:
```

**Returns**:
```python
{
    "train": DataLoader,
    "val": DataLoader,
    "test": DataLoader,
}
```

**Example**:
```python
from src.tempo_airnow_no2.dataset import create_dataloaders

dataloaders = create_dataloaders(
    train_df=df_train,
    val_df=df_val,
    test_df=df_test,
    feature_columns=feature_cols,
    sequence_length=24,
    batch_size=32,
)

# Use in training loop
for epoch in range(num_epochs):
    for batch in dataloaders["train"]:
        X, y = batch["X"], batch["y"]
        # ... training code ...
```

---

## Integration Example: End-to-End Workflow

```python
import pandas as pd
from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps
from src.tempo_airnow_no2.dataset import create_dataloaders
from src.tempo_airnow_no2.config import ACTIVE_PREDICTORS

# 1. Load raw data
df_raw = pd.read_csv("modeling_data.csv")

# 2. Preprocess: gap handling + imputation indicators
df_processed = process_missing_data_and_gaps(
    df_raw,
    station_col="site_id",
    max_gap_hours=3
)

# 3. Split into train/val/test (preserving chronological order)
# ... use existing splits.py or custom logic ...
df_train = df_processed[df_processed["timestamp"] < "2024-06-01"]
df_val = df_processed[(df_processed["timestamp"] >= "2024-06-01") & (df_processed["timestamp"] < "2024-07-01")]
df_test = df_processed[df_processed["timestamp"] >= "2024-07-01"]

# 4. Create DataLoaders with gap-aware sequences
dataloaders = create_dataloaders(
    train_df=df_train,
    val_df=df_val,
    test_df=df_test,
    feature_columns=ACTIVE_PREDICTORS,  # 22-predictor schema
    sequence_length=24,                  # 24-hour lookback
    batch_size=32,
)

# 5. Train model with temporal sequences
model = MyGNNModel(num_features=len(ACTIVE_PREDICTORS))

for epoch in range(num_epochs):
    for batch in dataloaders["train"]:
        X, y = batch["X"], batch["y"]
        metadata = batch["metadata"]
        
        # X shape: (batch_size=32, sequence_length=24, features=22)
        # y shape: (batch_size=32,)
        
        pred = model(X)
        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## Testing

Run the comprehensive test suite:
```bash
cd /mnt/data3/isybelle1118/TEMPO_AirNow_NO2
python scripts/test_preprocessing_dataset.py
```

**Test Coverage**:
- ✓ Hourly reindexing per station
- ✓ Short-gap imputation (3-hour threshold)
- ✓ Long-gap preservation (NaN retention)
- ✓ TEMPO availability flagging
- ✓ Gap validation reporting
- ✓ TemporalGraphDataset creation
- ✓ Sample access and structure
- ✓ DataLoader batch creation
- ✓ Metadata preservation

---

## Data Quality Guarantees

### Preprocessing.py
- **Per-station isolation**: No cross-station feature leakage
- **Split-aware interpolation**: Respects data split boundaries (when applied per-split)
- **Configurable gap threshold**: Default 3 hours, adjustable via `max_gap_hours`
- **Indicator preservation**: `is_target_imputed` and `tempo_available` flags always present

### Dataset.py
- **Hourly continuity**: Validates all lookback windows are hourly-contiguous
- **NaN detection**: Skips windows with un-imputed target NaNs
- **Flexible skip logic**: Customizable via `validate_contiguity` flag
- **Batch safety**: Collate function preserves all metadata

---

## Notes

1. **TEMPO Handling**: Unlike target variables, missing TEMPO NO2 is filled with 0.0 and flagged via `tempo_available`. This allows models to learn that certain conditions (nighttime, heavy clouds) yield no satellite signal.

2. **Feature Imputation**: Only ERA5 meteorology is interpolated for short gaps. Satellite features (tempo_*) are not interpolated; instead, they're filled with 0.0 and flagged.

3. **Long Gaps**: Any outage > 3 hours leaves the target as NaN, which causes the Dataset to skip that lookback window. This prevents training on data spanning unknown periods.

4. **Chronological Integrity**: Each station is processed independently, preserving chronological order and preventing temporal leakage.

---

## Files

- `src/tempo_airnow_no2/preprocessing.py`: Gap handling and imputation
- `src/tempo_airnow_no2/dataset.py`: PyTorch Dataset for temporal sequences
- `scripts/test_preprocessing_dataset.py`: Comprehensive test suite
