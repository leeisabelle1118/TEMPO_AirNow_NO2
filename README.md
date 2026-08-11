# TEMPO_AirNow_NO2

Minimal repository for predicting ground-level AirNow NO2 from TEMPO NO2_L3_V03 data.

## Scope

This repo is intentionally small and focused on one task:

1. Load TEMPO NO2_L3_V03 data and extract core features.
2. Merge TEMPO and AirNow CSV data.
3. Train a single baseline model.
4. Evaluate model performance.

## Project Structure

```text
TEMPO_AirNow_NO2/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── outputs/
├── scripts/
│   ├── load_data.py
│   ├── load_tempo_no2_l3_v03.py
│   ├── train.py
│   └── evaluate.py
├── src/
│   └── tempo_airnow_no2/
│       ├── baseline.py
│       ├── data_loading.py
│       ├── training.py
│       └── evaluation.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Expected Input Columns

### TEMPO NO2_L3_V03 Input

The Step A loader supports:

- CSV files (`.csv`)
- NetCDF/HDF files (`.nc`, `.nc4`, `.h5`, `.hdf5`)

It extracts a processed table with:

- `timestamp`
- `latitude`
- `longitude`
- one primary NO2 column normalized to `tempo_no2`
- any additional NO2-related columns found in the source

### TEMPO CSV (`data/raw/tempo_no2.csv`)
- `station_id`
- `timestamp` (ISO format recommended)
- `tempo_no2`

### AirNow CSV (`data/raw/airnow_no2.csv`)
- `station_id`
- `timestamp`
- `airnow_no2`

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Step A: load TEMPO NO2_L3_V03 and extract features:

```bash
python scripts/load_tempo_no2_l3_v03.py \
  --tempo-input data/raw/tempo_no2_l3_v03.nc \
  --output-csv data/processed/tempo_no2_l3_features.csv
```

3. Build aligned TEMPO-AirNow modeling dataframe:

```bash
python scripts/load_data.py \
  --tempo-root data/raw/TEMPO_NO2_L3_V03 \
  --airnow-root data/raw/AirNow \
  --output-csv data/processed/modeling_dataframe.csv
```

This step now also adds time-based features (`hour_of_day`, `day_of_week`,
`is_weekend`, `month`, `season`, `doy_sin`, `doy_cos`) and optional
spike-sensitive features (`tempo_no2_lag_1`, `tempo_no2_lag_3`,
`tempo_no2_roll_mean_3`, `tempo_no2_roll_std_3`, `tempo_no2_delta_prev`).
Spike-sensitive features are computed from past values only within each site.

4. Train one hybrid model family:

```bash
# GNN-Transformer
python scripts/train.py \
  --dataset-csv data/processed/modeling_dataframe.csv \
  --model-family gnn_transformer

# GNN-Mamba
python scripts/train.py \
  --dataset-csv data/processed/modeling_dataframe.csv \
  --model-family gnn_mamba
```

Both models use the same strict chronological split:

- train: 2023-07-01 to 2024-05-31
- validation: 2024-06-01 to 2024-06-30
- test: 2024-07-01 to 2024-09-30

They also share the same spatial kNN graph construction and node features (see `src/tempo_airnow_no2/graph.py`).

Each model trains independently and writes separate artifacts:

- model: `models/<model_family>.joblib`
- training artifacts: `outputs/<model_family>/training_artifacts.json`

5. Evaluate one hybrid model family:

```bash
python scripts/evaluate.py \
  --dataset-csv data/processed/modeling_dataframe.csv \
  --model-family gnn_transformer
```

Evaluation outputs follow the same schema for direct comparison:

- `outputs/<model_family>/evaluation_metrics.json`
- `outputs/<model_family>/predictions_validation.csv`
- `outputs/<model_family>/predictions_test.csv`

## Model Families

Two hybrid architectures are supported:

| Family | Graph layer | Head |
|---|---|---|
| `gnn_transformer` | kNN spatial aggregation (k=5) | MLP 128→64→32 |
| `gnn_mamba` | kNN spatial aggregation (k=5) | HistGradientBoosting |
