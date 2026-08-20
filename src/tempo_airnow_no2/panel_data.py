"""Builds a dense (time x station x feature) panel tensor for the sequence
GNN models, as opposed to the flat per-row tabular format used by the
sklearn baseline pipeline (training.py + models/gnn_transformer.py +
models/gnn_mamba.py).

Missing hours per station are reindexed onto a continuous hourly grid
(same spirit as the project's existing continuous hourly `pd.date_range`
reindexing used for plotting) rather than silently dropped, so gaps stay
explicit. A binary availability mask is appended as its own feature
channel per station-timestep, in the spirit of the planned
`tempo_available` indicator.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass
class StationTimePanel:
    features: np.ndarray          # (T, N, F) float32, NaNs already filled
    target: np.ndarray            # (T, N) float32, NaN where no AirNow reading
    availability: np.ndarray      # (T, N) bool - True where a real row existed
    timestamps: pd.DatetimeIndex  # length T
    station_ids: list[str]        # length N
    station_coords: np.ndarray    # (N, 2) lat/lon, station order matches station_ids
    feature_columns: list[str]    # length F (includes the appended mask column)


def build_station_time_panel(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    station_col: str,
    timestamp_col: str,
    freq: str = "1h",
    ffill_limit: int = 6,
    train_start=None,
    train_end=None,
) -> StationTimePanel:
    """Pivot a flat (row-per-station-per-timestamp) dataframe into a dense panel.

    If `station_col` isn't present (the current pipeline drops explicit
    station ids after TEMPO/AirNow alignment), one is derived from rounded
    (latitude, longitude) — matching the same rounding convention used
    elsewhere in the repo (data_loading.align_tempo_airnow).

    `train_start`/`train_end` bound the window used to compute the median
    fallback for gaps too long to forward-fill. When omitted, the median is
    computed over the full panel (train+val+test), which leaks val/test
    values into the imputed train rows — pass the train window to match
    `standardize_panel_features`'s train-only-stats discipline.
    """
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)

    if station_col not in df.columns:
        df[station_col] = (
            df["latitude"].round(3).astype(str) + "_" + df["longitude"].round(3).astype(str)
        )

    station_ids = sorted(df[station_col].unique().tolist())
    station_index = {sid: i for i, sid in enumerate(station_ids)}
    n_stations = len(station_ids)

    # Floor/ceil to the freq grid: raw min/max (e.g. TEMPO's ~15:13:07 pass
    # time) don't sit on round-hour boundaries, but rows are snapped onto the
    # grid below via `.dt.round(freq)` — building the grid from unrounded
    # min/max would offset every grid point away from any row's rounded
    # timestamp, silently dropping 100% of rows (caught via real-data dry run;
    # the synthetic smoke test's on-the-hour timestamps never hit this).
    full_index = pd.date_range(
        df[timestamp_col].min().floor(freq), df[timestamp_col].max().ceil(freq), freq=freq, tz="UTC"
    )
    t_index = {ts: i for i, ts in enumerate(full_index)}
    n_time = len(full_index)
    n_feat = len(feature_columns)

    features = np.full((n_time, n_stations, n_feat), np.nan, dtype=np.float32)
    target = np.full((n_time, n_stations), np.nan, dtype=np.float32)
    availability = np.zeros((n_time, n_stations), dtype=bool)

    # Snap timestamps onto the grid (guards against minor jitter without
    # silently dropping rows the way an exact-match reindex would).
    snapped = df[timestamp_col].dt.round(freq)
    row_t = snapped.map(t_index)
    row_s = df[station_col].map(station_index)
    valid_rows = row_t.notna() & row_s.notna()

    df_valid = df.loc[valid_rows]
    row_t_arr = row_t.loc[valid_rows].to_numpy(dtype=int)
    row_s_arr = row_s.loc[valid_rows].to_numpy(dtype=int)

    feat_values = (
        df_valid.reindex(columns=feature_columns)
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )
    features[row_t_arr, row_s_arr, :] = feat_values
    availability[row_t_arr, row_s_arr] = True

    if target_col in df_valid.columns:
        target[row_t_arr, row_s_arr] = pd.to_numeric(df_valid[target_col], errors="coerce").to_numpy(
            dtype=np.float32
        )

    station_coords = np.zeros((n_stations, 2), dtype=np.float64)
    coords_lookup = df.groupby(station_col)[["latitude", "longitude"]].mean()
    for sid, i in station_index.items():
        station_coords[i] = coords_lookup.loc[sid].to_numpy()

    # Bounded forward-fill per station, then column-wise median for any gaps
    # too long to forward-fill (e.g. leading NaNs before a station's first
    # reading). This is a deliberate, explicit choice — not a silent one —
    # and it's why `row_available` below matters: the model can still learn
    # to distrust filled steps instead of treating them as ground truth.
    for s in range(n_stations):
        station_df = pd.DataFrame(features[:, s, :])
        station_df = station_df.ffill(limit=ffill_limit)
        features[:, s, :] = station_df.to_numpy()

    if train_start is not None and train_end is not None:
        train_mask_time = (full_index >= pd.Timestamp(train_start, tz="UTC")) & (
            full_index <= pd.Timestamp(train_end, tz="UTC")
        )
        if not train_mask_time.any():
            raise ValueError(f"No panel timestamps fall inside the train window [{train_start}, {train_end}].")
        col_median = np.nanmedian(features[train_mask_time].reshape(-1, n_feat), axis=0)
    else:
        col_median = np.nanmedian(features.reshape(-1, n_feat), axis=0)
    nan_mask = np.isnan(features)
    features = np.where(nan_mask, col_median[None, None, :], features).astype(np.float32)

    features = np.concatenate([features, availability.astype(np.float32)[..., None]], axis=-1)
    feature_columns_out = list(feature_columns) + ["row_available"]

    return StationTimePanel(
        features=features,
        target=target,
        availability=availability,
        timestamps=full_index,
        station_ids=station_ids,
        station_coords=station_coords,
        feature_columns=feature_columns_out,
    )


def standardize_panel_features(panel: StationTimePanel, train_start, train_end) -> tuple[StationTimePanel, dict]:
    """Z-score standardize panel.features using only train-window statistics.

    Raw tempo_no2-derived columns run ~1e15 while the rest (lat/lon,
    calendar features) are O(1)-O(100); without this, the Mamba temporal
    head's exponential state decay overflows to NaN within the first
    step (confirmed via the smoke test), and the Transformer head trains
    but the attention/linear layers are dominated by the largest-scale
    columns. Stats are computed from the train window only, matching the
    sklearn baseline pipeline's StandardScaler (which is fit on train and
    applied to val/test), to avoid leaking val/test statistics.

    The trailing `row_available` mask column (already 0/1) is left
    unscaled.
    """
    train_start = pd.Timestamp(train_start, tz="UTC")
    train_end = pd.Timestamp(train_end, tz="UTC")
    train_mask = (panel.timestamps >= train_start) & (panel.timestamps <= train_end)
    if not train_mask.any():
        raise ValueError(f"No panel timestamps fall inside the train window [{train_start}, {train_end}].")

    n_feat = panel.features.shape[-1]
    mask_col = n_feat - 1  # row_available, appended last by build_station_time_panel

    train_slice = panel.features[train_mask, :, :mask_col].reshape(-1, mask_col)
    mean = train_slice.mean(axis=0)
    std = train_slice.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    features = panel.features.copy()
    features[:, :, :mask_col] = (features[:, :, :mask_col] - mean[None, None, :]) / std[None, None, :]

    standardized = replace(panel, features=features.astype(np.float32))
    stats = {
        "feature_columns": panel.feature_columns[:mask_col],
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return standardized, stats
