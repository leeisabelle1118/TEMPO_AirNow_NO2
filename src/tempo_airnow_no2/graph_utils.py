"""kNN adjacency construction for the *learnable* GNN spatial encoder used by
models/gnn_temporal.py.

This is deliberately separate from models/shared_graph.py's
GraphNodeFeatureAggregator: that class does static kNN neighbour-*mean*
feature concatenation (no learnable weights, no message passing). Here we
only fix *which* stations are neighbours (same k-NN-on-centroids idea); the
actual feature mixing happens in a trainable GCNLayer (see gnn_temporal.py),
which is what makes this a real graph neural network rather than a spatial
smoothing feature.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_knn_adjacency(station_coords: np.ndarray, k: int = 5) -> np.ndarray:
    """Symmetric-normalized kNN adjacency with self-loops: D^-1/2 (A+I) D^-1/2.

    Returns a dense (N, N) float32 array. Dense is fine at N ~ a few hundred
    stations; switch to a sparse representation if you scale to thousands.
    """
    n = station_coords.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 stations to build a graph.")
    k_eff = min(k, n - 1)

    nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm="ball_tree").fit(station_coords)
    _, indices = nn.kneighbors(station_coords)

    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in indices[i, 1:]:  # skip index 0 (the station itself)
            adj[i, j] = 1.0
            adj[j, i] = 1.0  # symmetrize — kNN is not symmetric by default

    adj += np.eye(n, dtype=np.float32)  # self-loops, standard GCN trick

    degree = adj.sum(axis=1)
    d_inv_sqrt = np.zeros_like(degree)
    nonzero = degree > 0
    d_inv_sqrt[nonzero] = np.power(degree[nonzero], -0.5)
    d_mat = np.diag(d_inv_sqrt)
    return (d_mat @ adj @ d_mat).astype(np.float32)
