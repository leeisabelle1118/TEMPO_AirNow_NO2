"""Temporal backbones shared by the GNN-Transformer and GNN-Mamba models.

Both take the same (B, T, H) sequence of per-timestep GNN embeddings for the
target station and return a single pooled (B, H) vector — this is the part
that actually implements the "attention vs selective SSM" comparison; the
existing sklearn pipeline (models/gnn_transformer.py, models/gnn_mamba.py)
does not have an equivalent to either of these.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba as _MambaSSM

    HAS_MAMBA_SSM = True
except ImportError:
    HAS_MAMBA_SSM = False


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerTemporalHead(nn.Module):
    """Multi-head self-attention over the T-step lookback window. O(T^2)."""

    def __init__(self, d_model: int, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_enc(x)
        x = self.encoder(x)
        return x.mean(dim=1)


class _MinimalSelectiveSSMBlock(nn.Module):
    """Pure-PyTorch fallback selective SSM — a diagonal S4D-style state with
    an input-dependent step size (the same "selection" idea Mamba uses) —
    for when the `mamba-ssm` CUDA package isn't installed.

    This is O(T) in sequence length like real Mamba (it's a sequential scan,
    not full attention), but it's a Python-level loop rather than a fused
    hardware-aware parallel scan, so it will be *slower in wall-clock terms*
    than the real kernel despite the same asymptotic complexity. For the
    runtime-efficiency comparison you actually want to put in the paper,
    install `mamba-ssm` on a CUDA machine — this fallback is for
    correctness-checking and CPU development only.
    """

    def __init__(self, d_model: int, d_state: int = 16, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model)
        self.delta_proj = nn.Linear(d_model, d_model)
        self.A_log = nn.Parameter(torch.randn(d_model, d_state) * 0.01 - 1.0)
        # B/C at 0.1 (not 0.01) so the SSM path contributes a meaningful signal
        # from step 1 instead of relying on gradients to grow it from near-zero
        # (with D=1 dominating the residual, a too-small B/C effectively leaves
        # the SSM branch a no-op for the first several epochs).
        self.B = nn.Parameter(torch.randn(d_model, d_state) * 0.1)
        self.C = nn.Parameter(torch.randn(d_model, d_state) * 0.1)
        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        residual = x
        u = self.in_proj(x)
        delta = F.softplus(self.delta_proj(u))  # (B,T,D) input-dependent selection
        a = -torch.exp(self.A_log)  # (D, d_state) — kept negative for stable decay

        state = x.new_zeros(b, self.d_model, self.d_state)
        ys = []
        for step in range(t):
            dt = delta[:, step, :].unsqueeze(-1)  # (B,D,1)
            da = torch.exp(dt * a.unsqueeze(0))  # (B,D,d_state) discretized decay
            db = dt * self.B.unsqueeze(0)  # (B,D,d_state)
            state = state * da + db * u[:, step, :].unsqueeze(-1)  # selective update
            y_step = (state * self.C.unsqueeze(0)).sum(-1) + self.D * u[:, step, :]
            ys.append(y_step)
        y = torch.stack(ys, dim=1)
        y = self.dropout(self.out_proj(y))
        return self.norm(residual + y)


class MambaTemporalHead(nn.Module):
    """Selective state-space backbone over the T-step lookback window. O(T)."""

    def __init__(self, d_model: int, num_layers: int = 2, d_state: int = 16, dropout: float = 0.1):
        super().__init__()
        self._real_mamba = HAS_MAMBA_SSM
        if HAS_MAMBA_SSM:
            self.layers = nn.ModuleList(
                [_MambaSSM(d_model=d_model, d_state=d_state, d_conv=4, expand=2) for _ in range(num_layers)]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList(
                [_MinimalSelectiveSSMBlock(d_model, d_state=d_state, dropout=dropout) for _ in range(num_layers)]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = self.norms[i](x + layer(x)) if self._real_mamba else layer(x)
        return x.mean(dim=1)
