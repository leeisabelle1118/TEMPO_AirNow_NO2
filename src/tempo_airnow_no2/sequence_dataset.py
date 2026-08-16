"""Windowed torch Dataset over a StationTimePanel for the GNN-Transformer /
GNN-Mamba sequence models.

Each sample is one (target station, window end time) pair. __getitem__
returns the *entire* panel slice (all stations) for the T-step lookback
window, because the GCN layer needs neighbour features at every timestep —
only after graph encoding does the model extract the target station's
resulting embedding sequence for the temporal head (see
models/gnn_temporal.py:GraphTemporalNet.forward).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .panel_data import StationTimePanel


class StationWindowDataset(Dataset):
    """horizon=0 (default): nowcast — predict the target at the same timestep
    as the last step of the input window (original behavior).
    horizon=h>0: forecast — input window still ends at t_end, but the target
    is read from t_end+h instead, so the model must predict h steps ahead of
    what it has seen.
    """

    def __init__(self, panel: StationTimePanel, start_ts, end_ts, seq_len: int = 24, horizon: int = 0):
        self.panel = panel
        self.seq_len = seq_len
        self.horizon = horizon
        self.features = torch.from_numpy(panel.features)  # (T, N, F)
        self.target = torch.from_numpy(panel.target)  # (T, N)

        ts = panel.timestamps
        start_ts = pd.Timestamp(start_ts, tz="UTC") if not isinstance(start_ts, pd.Timestamp) else start_ts
        end_ts = pd.Timestamp(end_ts, tz="UTC") if not isinstance(end_ts, pd.Timestamp) else end_ts

        n_time = panel.target.shape[0]
        in_range = (ts >= start_ts) & (ts <= end_ts)

        # target_mask is evaluated at t_end+horizon, but in_range/window bounds
        # are still keyed on t_end (the last timestep the model actually sees).
        target_valid = ~np.isnan(panel.target)  # (T, N)
        shifted_target_valid = np.zeros_like(target_valid)
        if horizon == 0:
            shifted_target_valid = target_valid
        else:
            shifted_target_valid[: n_time - horizon, :] = target_valid[horizon:, :]

        valid_mask = shifted_target_valid.copy()
        valid_mask[: seq_len - 1, :] = False
        valid_mask[n_time - horizon :, :] = False  # t_end+horizon must stay in bounds
        valid_mask[~in_range, :] = False

        t_idx, s_idx = np.where(valid_mask)
        if len(t_idx) == 0:
            raise ValueError(
                f"No valid (station, window) samples found in range [{start_ts}, {end_ts}] "
                f"with horizon={horizon}. Check that the panel's timestamp range actually "
                "overlaps this split window."
            )
        self.samples = list(zip(t_idx.tolist(), s_idx.tolist()))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        t_end, station_idx = self.samples[idx]
        t_start = t_end - self.seq_len + 1
        window = self.features[t_start : t_end + 1]  # (T, N, F)
        y = self.target[t_end + self.horizon, station_idx]
        return window, station_idx, y
