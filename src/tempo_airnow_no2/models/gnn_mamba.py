from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .shared_graph import DEFAULT_K, GraphNodeFeatureAggregator


def build_gnn_mamba(k_neighbors: int = DEFAULT_K) -> Pipeline:
    """GNN-Mamba: spatial kNN graph aggregation → gradient-boosting sequential head."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("graph", GraphNodeFeatureAggregator(k=k_neighbors)),
            ("scaler", StandardScaler()),
            ("regressor", HistGradientBoostingRegressor(max_iter=500, random_state=42)),
        ]
    )
