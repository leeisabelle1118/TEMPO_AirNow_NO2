from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_features(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    tempo_col: str = "tempo_no2",
    station_col: str = "station_id",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    include_spike_features: bool = True,
) -> pd.DataFrame:
    """Add time and optional spike-sensitive features without future leakage."""
    out = df.copy()
    out[timestamp_col] = pd.to_datetime(out[timestamp_col], utc=True, errors="coerce")
    out = out.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)

    out = _add_time_features(out, timestamp_col=timestamp_col)
    out = _add_site_id(out, station_col=station_col, lat_col=lat_col, lon_col=lon_col)

    if include_spike_features and tempo_col in out.columns:
        out = _add_spike_sensitive_features(
            out,
            tempo_col=tempo_col,
            timestamp_col=timestamp_col,
            group_col="site_id",
        )

    return out


def _add_time_features(df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
    ts = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")

    out = df.copy()
    out["hour_of_day"] = ts.dt.hour.astype("Int64")
    out["day_of_week"] = ts.dt.dayofweek.astype("Int64")
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype("Int64")
    out["month"] = ts.dt.month.astype("Int64")
    out["season"] = ts.dt.month.map(_month_to_season).astype("Int64")

    day_of_year = ts.dt.dayofyear.astype(float)
    angle = 2.0 * np.pi * day_of_year / 365.25
    out["doy_sin"] = np.sin(angle)
    out["doy_cos"] = np.cos(angle)
    return out


def _add_site_id(
    df: pd.DataFrame,
    station_col: str,
    lat_col: str,
    lon_col: str,
) -> pd.DataFrame:
    out = df.copy()
    if station_col in out.columns:
        site = out[station_col].astype(str).str.strip()
        site = site.mask(site.eq(""), other=pd.NA)
    else:
        site = pd.Series(pd.NA, index=out.index, dtype="object")

    if lat_col in out.columns and lon_col in out.columns:
        fallback = out[lat_col].round(3).astype(str) + "_" + out[lon_col].round(3).astype(str)
    else:
        fallback = pd.Series("global", index=out.index)

    out["site_id"] = site.fillna(fallback)
    return out


def _add_spike_sensitive_features(
    df: pd.DataFrame,
    tempo_col: str,
    timestamp_col: str,
    group_col: str,
) -> pd.DataFrame:
    out = df.sort_values([group_col, timestamp_col]).copy()

    grouped = out.groupby(group_col, sort=False)[tempo_col]
    out["tempo_no2_lag_1"] = grouped.shift(1)
    out["tempo_no2_lag_3"] = grouped.shift(3)

    # Shift by 1 first to ensure rolling windows use only past observations.
    prev = grouped.shift(1)
    out["tempo_no2_roll_mean_3"] = prev.groupby(out[group_col], sort=False).rolling(
        window=3, min_periods=1
    ).mean().reset_index(level=0, drop=True)
    out["tempo_no2_roll_std_3"] = prev.groupby(out[group_col], sort=False).rolling(
        window=3, min_periods=2
    ).std().reset_index(level=0, drop=True)
    out["tempo_no2_delta_prev"] = out[tempo_col] - out["tempo_no2_lag_1"]

    return out.sort_values(timestamp_col).reset_index(drop=True)


def _month_to_season(month: int) -> int:
    # 1: DJF, 2: MAM, 3: JJA, 4: SON
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4
