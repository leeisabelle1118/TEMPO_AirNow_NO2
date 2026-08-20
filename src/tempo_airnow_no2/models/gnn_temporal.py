"""Shared learnable GNN spatial encoder + swappable temporal head.

This is the real GNN+Transformer / GNN+Mamba comparison — distinct from the
existing sklearn pipeline (models/gnn_transformer.py, models/gnn_mamba.py),
which, per the current implementation, applies a static kNN neighbour-mean
feature (models/shared_graph.py) followed by an MLPRegressor or
HistGradientBoostingRegressor, with no learned graph layer and no temporal
sequence model.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .temporal_heads import MambaTemporalHead, TransformerTemporalHead


class GCNLayer(nn.Module):
    """One graph-convolution step: linear transform + normalized-adjacency
    aggregation, applied independently at every timestep and batch element
    via einsum broadcasting over the leading (batch, time) dims.

    `adj` already carries a normalized self-loop (build_knn_adjacency adds
    the identity before D^-1/2 A D^-1/2 normalization), but that ties the
    self contribution to the same weight matrix as the neighbor aggregation
    and to the same normalization factor as every other edge. `self_linear`
    gives the station's own features an independent, unnormalized path so
    the model can learn "trust my own reading" and "trust my neighbors"
    with separate weights, rather than sharing one W across both.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.self_linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (..., N, in_dim), adj: (N, N) -> (..., N, out_dim)
        support = self.linear(x)
        neighbor_agg = torch.einsum("ij,...jd->...id", adj, support)
        return neighbor_agg + self.self_linear(x)


class GraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gcn1 = GCNLayer(in_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.act(self.gcn1(x, adj)))
        h = self.dropout(self.act(self.gcn2(h, adj)))
        return h  # (..., N, hidden_dim)


class GraphTemporalNet(nn.Module):
    """Input x: (B, T, N, F) — all-station windows.
    target_idx: (B,) long tensor — which of the N stations to predict for.
    Output: (B,) scalar NO2 prediction per batch element.
    """

    def __init__(
        self,
        in_dim: int,
        adjacency: torch.Tensor,
        temporal_head: nn.Module,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.graph_encoder = GraphEncoder(in_dim, hidden_dim, dropout=dropout)
        self.temporal_head = temporal_head
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = x.shape
        encoded = self.graph_encoder(x, self.adjacency)  # (B, T, N, H)

        batch_ar = torch.arange(b, device=x.device).unsqueeze(1).expand(b, t)
        time_ar = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        target_ar = target_idx.unsqueeze(1).expand(b, t)
        target_station_seq = encoded[batch_ar, time_ar, target_ar]  # (B, T, H)

        pooled = self.temporal_head(target_station_seq)  # (B, H)
        return self.output(pooled).squeeze(-1)


def build_gnn_transformer_temporal(
    in_dim: int,
    adjacency: torch.Tensor,
    hidden_dim: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    dropout: float = 0.1,
) -> GraphTemporalNet:
    head = TransformerTemporalHead(d_model=hidden_dim, nhead=nhead, num_layers=num_layers, dropout=dropout)
    return GraphTemporalNet(in_dim=in_dim, adjacency=adjacency, temporal_head=head, hidden_dim=hidden_dim, dropout=dropout)


def build_gnn_mamba_temporal(
    in_dim: int,
    adjacency: torch.Tensor,
    hidden_dim: int = 64,
    num_layers: int = 2,
    d_state: int = 16,
    dropout: float = 0.1,
) -> GraphTemporalNet:
    head = MambaTemporalHead(d_model=hidden_dim, num_layers=num_layers, d_state=d_state, dropout=dropout)
    return GraphTemporalNet(in_dim=in_dim, adjacency=adjacency, temporal_head=head, hidden_dim=hidden_dim, dropout=dropout)
