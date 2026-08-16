"""Aggregate the hourly TEMPO/AirNow modeling dataframe to daily station means,
then re-run feature engineering on the daily series so lag/rolling features are
computed at daily granularity (lag_1 = yesterday, lag_3 = 3 days ago) instead of
being hourly-granularity features averaged into something meaningless.
"""
from __future__ import annotations

import pandas as pd

from .features import engineer_features

BASE_RAW_COLUMNS = ["timestamp", "station_id", "latitude", "longitude", "tempo_no2", "airnow_no2"]


def resample_to_daily(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    station_col: str = "station_id",
) -> pd.DataFrame:
    raw = df[[c for c in BASE_RAW_COLUMNS if c in df.columns]].copy()
    raw[timestamp_col] = pd.to_datetime(raw[timestamp_col], utc=True).dt.floor("1D")

    daily = (
        raw.groupby([station_col, timestamp_col], as_index=False)[
            ["latitude", "longitude", "tempo_no2", "airnow_no2"]
        ]
        .mean()
    )
    return engineer_features(
        daily,
        timestamp_col=timestamp_col,
        tempo_col="tempo_no2",
        station_col=station_col,
        lat_col="latitude",
        lon_col="longitude",
        include_spike_features=True,
    )
