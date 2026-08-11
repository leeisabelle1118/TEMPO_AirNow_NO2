from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import NearestNeighbors

LAT_COL = "latitude"
LON_COL = "longitude"
DEFAULT_K = 5


class GraphNodeFeatureAggregator(BaseEstimator, TransformerMixin):
    """Station-level spatial kNN aggregation shared by both hybrid models.

    Graph is built on the ~197 unique station centroids (cols 0-1 = lat/lon),
    not on all rows, so fit+transform is O(n_stations²) instead of O(n_rows²).
    Output width = input_features * 2 (original + neighbour mean).
    """

    def __init__(self, k: int = DEFAULT_K) -> None:
        self.k = k

    def fit(self, X: np.ndarray, y=None) -> "GraphNodeFeatureAggregator":
        X = X.astype(np.float64)
        self._n_features = X.shape[1]

        # Identify unique stations by rounding the first two cols (lat, lon).
        coords = np.round(X[:, :2], 3)
        unique_coords, inverse = np.unique(coords, axis=0, return_inverse=True)
        n_stations = len(unique_coords)

        # Per-station mean of all features.
        station_means = np.array(
            [np.nanmean(X[inverse == s], axis=0) for s in range(n_stations)]
        )

        # kNN graph on station centroids only — tiny (197 × 197).
        k_eff = min(self.k, n_stations - 1)
        nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm="ball_tree").fit(unique_coords)
        # Exclude the station itself (index 0 of sorted neighbours).
        nbr_indices = nn.kneighbors(unique_coords, return_distance=False)[:, 1:]
        self._nbr_feats = station_means[nbr_indices].mean(axis=1)  # (n_stations, n_features)

        # Station lookup: nearest of the 197 centroids for any query row.
        self._station_nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree").fit(unique_coords)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float64)
        coords = np.round(X[:, :2], 3)
        station_idx = self._station_nn.kneighbors(coords, return_distance=False).ravel()
        return np.hstack([X, self._nbr_feats[station_idx]])

    def get_feature_names_out(self, input_features=None):
        base = (
            list(input_features)
            if input_features is not None
            else [f"f{i}" for i in range(self._n_features)]
        )
        return base + [f"{f}_nbr_mean" for f in base]


def build_graph_node_features(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    """Convert a modeling dataframe slice into a float array for the graph pipeline."""
    return (
        df.reindex(columns=feature_columns)
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64, na_value=np.nan)
    )
