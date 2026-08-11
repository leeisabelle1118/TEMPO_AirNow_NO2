from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .shared_graph import DEFAULT_K, GraphNodeFeatureAggregator

# MLP architecture: wide → narrow layers mimic multi-head attention depth
_HIDDEN_LAYERS = (128, 64, 32)


def build_gnn_transformer(k_neighbors: int = DEFAULT_K) -> Pipeline:
    """GNN-Transformer: spatial kNN graph aggregation → scaled MLP head."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("graph", GraphNodeFeatureAggregator(k=k_neighbors)),
            ("scaler", StandardScaler()),
            (
                "regressor",
                MLPRegressor(
                    hidden_layer_sizes=_HIDDEN_LAYERS,
                    activation="relu",
                    max_iter=500,
                    random_state=42,
                ),
            ),
        ]
    )
