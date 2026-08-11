"""Structured missing data imputation and gap-aware preprocessing.

This module handles:
1. Reindexing station time-series to continuous hourly grids.
2. Flagging TEMPO satellite availability without interpolating missing values.
3. Imputing short gaps (<= 3 hours) in target and ERA5 meteorology features.
4. Preserving long-gap (> 3 hours) NaNs to prevent sequence generation across outages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ERA5 meteorology features that should be interpolated for short gaps
ERA5_INTERPOLABLE_FEATURES = [
    "blh",
    "thermal_inversion_proxy",
    "u10",
    "v10",
    "t2m",
    "d2m",
    "sp",
    "tcc",
]

DEFAULT_TIME_COL = "timestamp"
DEFAULT_STATION_COL = "station_id"
DEFAULT_TARGET_COL = "airnow_no2"
DEFAULT_TEMPO_COL = "tempo_no2"

# Maximum gap (in hours) eligible for linear interpolation
MAX_INTERPOLABLE_GAP_HOURS = 3


def process_missing_data_and_gaps(
    df: pd.DataFrame,
    timestamp_col: str = DEFAULT_TIME_COL,
    station_col: str = "site_id",
    target_col: str = DEFAULT_TARGET_COL,
    tempo_col: str = DEFAULT_TEMPO_COL,
    max_gap_hours: int = MAX_INTERPOLABLE_GAP_HOURS,
) -> pd.DataFrame:
    """Process missing data and gaps per station, creating imputation indicators.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with timestamp, station (site_id), targets, and features.
        Assumed to be pre-sorted by station and timestamp.

    timestamp_col : str
        Column name for timestamps (default: 'timestamp').

    station_col : str
        Column name for station identifier (default: 'site_id').
        Used for groupby to prevent cross-station contamination.

    target_col : str
        AirNow NO2 target column name (default: 'airnow_no2').

    tempo_col : str
        TEMPO satellite NO2 column name (default: 'tempo_no2').

    max_gap_hours : int
        Maximum gap (inclusive) eligible for linear interpolation of target
        and ERA5 meteorology (default: 3 hours).

    Returns
    -------
    pd.DataFrame
        Original dataframe with added columns:
        - is_target_imputed: 1 if airnow_no2 was linearly interpolated, 0 if observed.
        - tempo_available: 1 if tempo_no2 was originally non-missing, 0 otherwise.
        For each station, the dataframe is reindexed to a continuous hourly grid.
    """
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")

    # Initialize indicator columns with defaults
    df["is_target_imputed"] = 0
    df["tempo_available"] = (df[tempo_col].notna()).astype(int)

    # Process each station independently
    groups = []
    for station_id, station_df in df.groupby(station_col, sort=False):
        station_df = station_df.copy()
        station_df = station_df.sort_values(timestamp_col).reset_index(drop=True)

        # Step 1: Reindex to continuous hourly grid
        station_df = _reindex_to_hourly_grid(station_df, timestamp_col)

        # Step 2: Record original TEMPO availability before imputation
        station_df["tempo_available"] = (station_df[tempo_col].notna()).astype(int)

        # Step 3: Identify gaps and interpolate short ones
        station_df = _impute_short_gaps(
            station_df,
            timestamp_col=timestamp_col,
            target_col=target_col,
            max_gap_hours=max_gap_hours,
        )

        # Step 4: Fill long-gap TEMPO with 0.0, rely on tempo_available flag
        station_df[tempo_col] = station_df[tempo_col].fillna(0.0)

        # Step 5: Fill other satellite/feature NaNs with column medians
        station_df = _fill_remaining_nans(station_df, target_col, tempo_col)

        groups.append(station_df)

    result = pd.concat(groups, ignore_index=True)
    result = result.sort_values([station_col, timestamp_col]).reset_index(drop=True)
    return result


def _reindex_to_hourly_grid(
    df: pd.DataFrame,
    timestamp_col: str,
) -> pd.DataFrame:
    """Reindex a station dataframe to a continuous hourly grid.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe for a single station, pre-sorted by timestamp.

    timestamp_col : str
        Column name for timestamps.

    Returns
    -------
    pd.DataFrame
        Dataframe reindexed to continuous hourly grid from min to max timestamp.
        Missing hours get rows of all NaN except timestamp.
    """
    if len(df) == 0:
        return df

    min_time = df[timestamp_col].min()
    max_time = df[timestamp_col].max()

    # Create continuous hourly grid
    hourly_grid = pd.date_range(start=min_time, end=max_time, freq="1h", tz="UTC")

    # Reindex on timestamp
    df = df.set_index(timestamp_col)
    df = df.reindex(hourly_grid)
    df[timestamp_col] = df.index
    df = df.reset_index(drop=True)

    return df


def _impute_short_gaps(
    df: pd.DataFrame,
    timestamp_col: str,
    target_col: str,
    max_gap_hours: int = 3,
) -> pd.DataFrame:
    """Identify and linearly interpolate short gaps in target and ERA5 features.

    Parameters
    ----------
    df : pd.DataFrame
        Station dataframe (after hourly reindexing).

    timestamp_col : str
        Column name for timestamps.

    target_col : str
        AirNow NO2 target column (e.g., 'airnow_no2').

    max_gap_hours : int
        Maximum gap (hours) eligible for interpolation.

    Returns
    -------
    pd.DataFrame
        Dataframe with:
        - Target and ERA5 features linearly interpolated within short gaps.
        - is_target_imputed set to 1 for interpolated target rows, 0 for observed.
        - Gaps > max_gap_hours left as NaN (except tempo_no2 which filled with 0.0 later).
    """
    df = df.copy()

    # Identify gaps in the target column
    target_notna = df[target_col].notna()
    gap_starts = (~target_notna & target_notna.shift(1)).idxmax() if (~target_notna).any() else None

    # Mark which rows have observed (non-imputed) target values
    df["is_target_imputed"] = 0

    # For each gap, check if it's short enough to interpolate
    for col in [target_col] + [c for c in ERA5_INTERPOLABLE_FEATURES if c in df.columns]:
        # Find contiguous NaN blocks
        notna = df[col].notna()
        gap_groups = (notna != notna.shift()).cumsum()

        for gap_id, group in df[~notna].groupby(gap_groups[~notna]):
            gap_size = len(group)

            if gap_size <= max_gap_hours:
                # Interpolate this short gap
                first_idx = group.index[0]
                last_idx = group.index[-1]

                # Linear interpolation between the boundaries
                if col == target_col:
                    # Mark these rows as imputed
                    df.loc[first_idx:last_idx, "is_target_imputed"] = 1

                # Use interpolate to fill within the window
                df[col] = df[col].interpolate(method="linear", limit=gap_size)

    return df


def _fill_remaining_nans(
    df: pd.DataFrame,
    target_col: str,
    tempo_col: str,
) -> pd.DataFrame:
    """Fill remaining NaNs with column medians.

    Parameters
    ----------
    df : pd.DataFrame
        Station dataframe after imputation.

    target_col : str
        Target column to preserve NaNs (do not fill).

    tempo_col : str
        TEMPO column (already filled with 0.0 by caller).

    Returns
    -------
    pd.DataFrame
        Dataframe with remaining NaNs filled by column median.
    """
    df = df.copy()

    # Do not fill target or tempo columns here (they are handled separately)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    skip_cols = {target_col, tempo_col, "is_target_imputed", "tempo_available"}
    fill_cols = [c for c in numeric_cols if c not in skip_cols]

    for col in fill_cols:
        median_val = df[col].median()
        if pd.notna(median_val):
            df[col] = df[col].fillna(median_val)

    return df


def validate_gap_continuity(
    df: pd.DataFrame,
    timestamp_col: str = DEFAULT_TIME_COL,
    target_col: str = DEFAULT_TARGET_COL,
    max_allowed_gap_hours: int = MAX_INTERPOLABLE_GAP_HOURS,
) -> dict[str, list[tuple[int, int]]]:
    """Validate that all target values in df either have short gaps or are NaN.

    Returns a dict mapping 'short_gaps' and 'long_gaps' to lists of (start_idx, end_idx)
    tuples indicating where gaps occur in the target column.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe (may contain multiple stations).

    timestamp_col : str
        Timestamp column name.

    target_col : str
        Target column name.

    max_allowed_gap_hours : int
        Threshold for gap classification.

    Returns
    -------
    dict
        Keys: 'short_gaps', 'long_gaps'
        Values: list of (start_idx, end_idx) tuples for each gap found.
    """
    result = {"short_gaps": [], "long_gaps": []}

    target_notna = df[target_col].notna()
    if target_notna.all():
        return result

    # Identify gap blocks
    gap_blocks = (target_notna != target_notna.shift()).cumsum()

    for gap_id, group in df[~target_notna].groupby(gap_blocks[~target_notna]):
        gap_size = len(group)
        start_idx = group.index[0]
        end_idx = group.index[-1]

        if gap_size <= max_allowed_gap_hours:
            result["short_gaps"].append((start_idx, end_idx))
        else:
            result["long_gaps"].append((start_idx, end_idx))

    return result
