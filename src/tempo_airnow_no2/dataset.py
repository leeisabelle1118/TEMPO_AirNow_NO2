"""PyTorch Dataset for gap-aware temporal sequence generation.

Implements TemporalGraphDataset which creates lookback windows while respecting:
1. Hourly continuity constraints (no time jumps).
2. Gap-aware validity checks (no lookback windows spanning un-imputed NaN outages).
3. Split-respecting boundaries (no interpolation across train/validation/test splits).
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DEFAULT_TIME_COL = "timestamp"
DEFAULT_STATION_COL = "site_id"
DEFAULT_TARGET_COL = "airnow_no2"


class TemporalGraphDataset(Dataset):
    """PyTorch Dataset generating gap-aware temporal lookback sequences.

    For each target time t, creates a lookback window of length `sequence_length`
    (e.g., 24 hours), ensuring:
    1. All time steps in the window are hourly-contiguous (diff == 1 hour).
    2. No NaN target values within the lookback window (unless imputed).
    3. All target values in the window either exist or were marked as imputed.
    4. The window stays within the station's data and doesn't cross long gaps.

    Attributes
    ----------
    dataframe : pd.DataFrame
        Input dataframe with timestamps, targets, features, and imputation flags.

    sequence_length : int
        Length of lookback window (in hours, assuming hourly frequency).

    feature_columns : list[str]
        Ordered list of feature column names to extract as input tensors.

    target_column : str
        Target column name (e.g., 'airnow_no2').

    timestamp_column : str
        Timestamp column name.

    station_column : str
        Station/site column name.

    is_imputed_column : str
        Indicator column showing which target values were interpolated
        (default: 'is_target_imputed').

    valid_indices : list[int]
        Indices of rows where a valid lookback window can be generated.
        Computed during initialization.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_columns: list[str],
        sequence_length: int = 24,
        target_column: str = DEFAULT_TARGET_COL,
        timestamp_column: str = DEFAULT_TIME_COL,
        station_column: str = DEFAULT_STATION_COL,
        is_imputed_column: str = "is_target_imputed",
        validate_contiguity: bool = True,
    ):
        """Initialize the temporal graph dataset.

        Parameters
        ----------
        dataframe : pd.DataFrame
            Input dataframe (pre-processed with imputation flags).

        feature_columns : list[str]
            Names of columns to use as input features.

        sequence_length : int
            Length of lookback window (default: 24 hours).

        target_column : str
            Target column name (default: 'airnow_no2').

        timestamp_column : str
            Timestamp column name (default: 'timestamp').

        station_column : str
            Station/site identifier column (default: 'site_id').

        is_imputed_column : str
            Column flagging imputed target values (default: 'is_target_imputed').

        validate_contiguity : bool
            If True, validate hourly contiguity and skip invalid windows
            (default: True).
        """
        self.dataframe = dataframe.copy().reset_index(drop=True)
        self.feature_columns = feature_columns
        self.sequence_length = sequence_length
        self.target_column = target_column
        self.timestamp_column = timestamp_column
        self.station_column = station_column
        self.is_imputed_column = is_imputed_column
        self.validate_contiguity = validate_contiguity

        # Validate required columns exist
        required_cols = {
            target_column,
            timestamp_column,
            station_column,
            is_imputed_column,
        }
        missing = required_cols - set(self.dataframe.columns)
        if missing:
            raise ValueError(f"Missing required columns in dataframe: {missing}")

        # Ensure timestamp is datetime
        self.dataframe[timestamp_column] = pd.to_datetime(
            self.dataframe[timestamp_column], utc=True, errors="coerce"
        )

        # Build valid indices list
        self.valid_indices = self._identify_valid_indices()

    def _identify_valid_indices(self) -> list[int]:
        """Identify indices where valid lookback windows can be generated.

        A window starting at index i (covering i to i+sequence_length-1)
        is valid if:
        1. i + sequence_length <= len(df)
        2. All target values in the window are non-NaN or marked as imputed.
        3. (Optional) All time steps are hourly-contiguous.

        Returns
        -------
        list[int]
            Sorted list of valid starting indices.
        """
        valid = []

        for i in range(len(self.dataframe) - self.sequence_length + 1):
            window_indices = np.arange(i, i + self.sequence_length)
            window = self.dataframe.iloc[window_indices]

            # Check 1: All target values must be non-NaN or imputed
            targets = window[self.target_column].values
            imputed_flags = window[self.is_imputed_column].values

            has_nan = pd.isna(targets)
            not_imputed = imputed_flags == 0

            if (has_nan & not_imputed).any():
                # Window contains un-imputed NaN targets
                continue

            # Check 2: (Optional) Validate hourly contiguity
            if self.validate_contiguity:
                if not self._is_hourly_contiguous(window):
                    continue

            valid.append(i)

        return valid

    def _is_hourly_contiguous(self, window: pd.DataFrame) -> bool:
        """Check if all time steps in window are hourly-contiguous.

        Parameters
        ----------
        window : pd.DataFrame
            Subset of dataframe representing a potential lookback window.

        Returns
        -------
        bool
            True if all consecutive timestamps differ by exactly 1 hour.
        """
        timestamps = pd.to_datetime(window[self.timestamp_column], utc=True)
        if len(timestamps) < 2:
            return True

        diffs = timestamps.diff()[1:]  # Skip first NaT
        expected_diff = pd.Timedelta(hours=1)

        return (diffs == expected_diff).all()

    def __len__(self) -> int:
        """Return number of valid samples."""
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Retrieve a sample by index.

        Parameters
        ----------
        idx : int
            Index of the sample to retrieve.

        Returns
        -------
        dict
            Dictionary with keys:
            - 'X': (sequence_length, num_features) float tensor of input features.
            - 'y': () float scalar tensor of target value at end of window.
            - 'timestamp': () pandas Timestamp of target time.
            - 'station': () station identifier string.
            - 'is_imputed': () int 0/1 flag indicating if target was imputed.
        """
        if idx < 0 or idx >= len(self.valid_indices):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")

        start_idx = self.valid_indices[idx]
        end_idx = start_idx + self.sequence_length

        window = self.dataframe.iloc[start_idx:end_idx]

        # Extract features
        X = window[self.feature_columns].values.astype(np.float32)
        X_tensor = torch.from_numpy(X)

        # Extract target (last row of window)
        target_value = float(window[self.target_column].iloc[-1])
        y_tensor = torch.tensor(target_value, dtype=torch.float32)

        # Extract metadata
        target_timestamp = window[self.timestamp_column].iloc[-1]
        target_station = window[self.station_column].iloc[-1]
        is_imputed = int(window[self.is_imputed_column].iloc[-1])

        return {
            "X": X_tensor,
            "y": y_tensor,
            "timestamp": target_timestamp,
            "station": target_station,
            "is_imputed": is_imputed,
        }

    def get_collate_fn(self):
        """Return a collate function for PyTorch DataLoader.

        Batches samples into:
        - X: (batch_size, sequence_length, num_features) tensor
        - y: (batch_size,) target tensor
        - metadata: dict with 'timestamps', 'stations', 'is_imputed' lists
        """

        def collate_fn(batch):
            X_list = [item["X"] for item in batch]
            y_list = [item["y"] for item in batch]
            timestamps = [item["timestamp"] for item in batch]
            stations = [item["station"] for item in batch]
            is_imputed = [item["is_imputed"] for item in batch]

            X = torch.stack(X_list, dim=0)  # (batch_size, sequence_length, features)
            y = torch.stack(y_list, dim=0)  # (batch_size,)

            return {
                "X": X,
                "y": y,
                "metadata": {
                    "timestamps": timestamps,
                    "stations": stations,
                    "is_imputed": is_imputed,
                },
            }

        return collate_fn

    def summary_stats(self) -> dict:
        """Return summary statistics about the dataset.

        Returns
        -------
        dict
            Keys: 'total_rows', 'valid_samples', 'invalid_samples',
                  'num_stations', 'date_range', 'feature_count'
        """
        total_rows = len(self.dataframe)
        valid_samples = len(self.valid_indices)
        invalid_samples = total_rows - valid_samples - self.sequence_length + 1

        num_stations = self.dataframe[self.station_column].nunique()
        min_date = self.dataframe[self.timestamp_column].min()
        max_date = self.dataframe[self.timestamp_column].max()

        return {
            "total_rows": total_rows,
            "valid_samples": valid_samples,
            "skipped_samples": invalid_samples,
            "num_stations": num_stations,
            "date_range": f"{min_date} to {max_date}",
            "feature_count": len(self.feature_columns),
        }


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
    """Create PyTorch DataLoaders for train, validation, and test splits.

    Parameters
    ----------
    train_df, val_df, test_df : pd.DataFrame
        Pre-processed dataframes for each split.

    feature_columns : list[str]
        List of feature column names.

    sequence_length : int
        Lookback window length (default: 24 hours).

    batch_size : int
        Batch size for DataLoader (default: 32).

    num_workers : int
        Number of workers for DataLoader (default: 0).

    target_column, timestamp_column, station_column, is_imputed_column : str
        Column names as per TemporalGraphDataset.

    Returns
    -------
    dict
        Keys: 'train', 'val', 'test'
        Values: torch.utils.data.DataLoader instances.
    """
    datasets = {}
    dataloaders = {}

    for split_name, split_df in [
        ("train", train_df),
        ("val", val_df),
        ("test", test_df),
    ]:
        dataset = TemporalGraphDataset(
            dataframe=split_df,
            feature_columns=feature_columns,
            sequence_length=sequence_length,
            target_column=target_column,
            timestamp_column=timestamp_column,
            station_column=station_column,
            is_imputed_column=is_imputed_column,
            validate_contiguity=True,
        )
        datasets[split_name] = dataset

        dataloaders[split_name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            collate_fn=dataset.get_collate_fn(),
            num_workers=num_workers,
            pin_memory=(num_workers > 0),
        )

    return dataloaders
