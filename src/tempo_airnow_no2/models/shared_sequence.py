from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def make_lookback_windows(
    X: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a 2-D feature array into overlapping lookback windows.

    Returns (windows, target_indices) where windows[i] = X[i : i+lookback]
    and target_indices[i] = i+lookback (the row index of the prediction target).
    Use this when upgrading to true sequence models that consume (T, F) inputs.
    """
    n_windows = len(X) - lookback
    if n_windows <= 0:
        raise ValueError(f"lookback={lookback} >= len(X)={len(X)}")
    windows = np.stack([X[i : i + lookback] for i in range(n_windows)])
    target_indices = np.arange(lookback, lookback + n_windows)
    return windows, target_indices


class TemporalLookbackTransformer(BaseEstimator, TransformerMixin):
    """In-pipeline lag augmentation for tabular hybrid models.

    Adds shifted copies of all input columns so the pipeline has explicit
    temporal context without requiring external feature engineering.
    NaN-fills the first `max(lags)` rows of each lagged column.
    """

    def __init__(self, lags: tuple[int, ...] = (1, 3)) -> None:
        self.lags = lags

    def fit(self, X: np.ndarray, y=None) -> "TemporalLookbackTransformer":
        self._n_features = X.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        parts = [X]
        for lag in self.lags:
            lagged = np.empty_like(X, dtype=np.float64)
            lagged[:lag] = np.nan
            lagged[lag:] = X[:-lag]
            parts.append(lagged)
        return np.hstack(parts)

    def get_feature_names_out(self, input_features=None):
        base = (
            list(input_features)
            if input_features is not None
            else [f"f{i}" for i in range(self._n_features)]
        )
        lagged = [f"{f}_lag{lag}" for lag in self.lags for f in base]
        return base + lagged
