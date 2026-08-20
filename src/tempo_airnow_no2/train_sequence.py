"""Training loop for the real GNN+Transformer / GNN+Mamba sequence models
(models/gnn_temporal.py). Parallel in spirit to training.py's sklearn-based
`_fit_with_checkpointing` loop (warm-start style early stopping on
validation RMSE), but for PyTorch models with an actual T=24h sequence.

Split windows are imported from splits.py's STRICT_SPLIT_WINDOWS so this
pipeline and the sklearn baseline pipeline stay in sync from a single
source of truth.

model_family values here ("gnn_transformer_temporal", "gnn_mamba_temporal")
are intentionally distinct from model_families.SUPPORTED_MODEL_FAMILIES
("gnn_transformer", "gnn_mamba") — see SUPPORTED_SEQUENCE_MODEL_FAMILIES
below for why.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .graph_utils import build_knn_adjacency
from .models.gnn_temporal import build_gnn_mamba_temporal, build_gnn_transformer_temporal
from .models.temporal_heads import HAS_MAMBA_SSM
from .panel_data import build_station_time_panel, standardize_panel_features
from .sequence_dataset import StationWindowDataset
from .splits import STRICT_SPLIT_WINDOWS

TRAIN_WINDOW = STRICT_SPLIT_WINDOWS["train"]
VAL_WINDOW = STRICT_SPLIT_WINDOWS["validation"]
TEST_WINDOW = STRICT_SPLIT_WINDOWS["test"]

# Deliberately distinct from model_families.SUPPORTED_MODEL_FAMILIES
# ("gnn_transformer", "gnn_mamba") — those name sklearn pipelines
# (static kNN feature + MLPRegressor/HistGradientBoostingRegressor, no
# learned graph layer, no sequence model) built in training.py. These
# name the real learned-GCN + Transformer/Mamba sequence models built in
# models/gnn_temporal.py. The two are not interchangeable: a checkpoint
# or model_family string from one pipeline cannot be fed into the other.
SUPPORTED_SEQUENCE_MODEL_FAMILIES = ("gnn_transformer_temporal", "gnn_mamba_temporal")


def train_gnn_sequence_model(
    df: pd.DataFrame,
    model_family: str,
    feature_columns: list[str],
    target_col: str,
    timestamp_col: str,
    station_col: str,
    model_out: str | Path,
    artifacts_out: str | Path,
    seq_len: int = 24,
    hidden_dim: int = 64,
    batch_size: int = 64,
    max_epochs: int = 500,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str | None = None,
) -> dict:
    if model_family not in SUPPORTED_SEQUENCE_MODEL_FAMILIES:
        hint = ""
        if model_family in ("gnn_transformer", "gnn_mamba"):
            hint = (
                f" {model_family!r} is the sklearn baseline pipeline's model_family "
                "(training.py / model_families.py) — it is a different model and is "
                "not accepted here."
            )
        raise ValueError(
            f"model_family must be one of {SUPPORTED_SEQUENCE_MODEL_FAMILIES}, got {model_family!r}.{hint}"
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    panel = build_station_time_panel(
        df=df,
        feature_columns=feature_columns,
        target_col=target_col,
        station_col=station_col,
        timestamp_col=timestamp_col,
        train_start=TRAIN_WINDOW[0],
        train_end=TRAIN_WINDOW[1],
    )
    panel, feature_scaler = standardize_panel_features(panel, *TRAIN_WINDOW)
    adjacency = torch.from_numpy(build_knn_adjacency(panel.station_coords, k=5)).to(device)

    train_ds = StationWindowDataset(panel, *TRAIN_WINDOW, seq_len=seq_len)
    val_ds = StationWindowDataset(panel, *VAL_WINDOW, seq_len=seq_len)
    test_ds = StationWindowDataset(panel, *TEST_WINDOW, seq_len=seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    in_dim = panel.features.shape[-1]
    builder = (
        build_gnn_transformer_temporal
        if model_family == "gnn_transformer_temporal"
        else build_gnn_mamba_temporal
    )
    model = builder(in_dim, adjacency, hidden_dim=hidden_dim).to(device)

    # SSM state params (A_log/B/C/D) are excluded from weight decay, matching
    # common practice for state-space models — decaying them pulls the
    # selective-scan dynamics toward zero rather than just regularizing
    # feature weights.
    no_decay_names = {"A_log", "B", "C", "D"}
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay_params if name.rsplit(".", 1)[-1] in no_decay_names else decay_params).append(param)
    optimizer = torch.optim.Adam(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    loss_fn = torch.nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    train_hist, val_hist = [], []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_sq_errors = []
        for window, station_idx, y in train_loader:
            window, station_idx, y = window.to(device), station_idx.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(window, station_idx)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_sq_errors.append(loss.item())
        train_rmse = float(np.sqrt(np.mean(train_sq_errors)))

        model.eval()
        val_sq_errors = []
        with torch.no_grad():
            for window, station_idx, y in val_loader:
                window, station_idx, y = window.to(device), station_idx.to(device), y.to(device)
                pred = model(window, station_idx)
                val_sq_errors.append(loss_fn(pred, y).item())
        val_rmse = float(np.sqrt(np.mean(val_sq_errors)))

        train_hist.append(train_rmse)
        val_hist.append(val_rmse)

        improved = val_rmse < best_val_rmse
        if improved:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        marker = " *" if improved else ""
        print(f"epoch {epoch:>4}  train_rmse={train_rmse:.4f}  val_rmse={val_rmse:.4f}  best={best_epoch}{marker}")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_rmse={best_val_rmse:.4f})")
            break

    if best_state is None:
        raise RuntimeError("Training loop finished without producing a best checkpoint.")
    model.load_state_dict(best_state)

    def _evaluate(loader) -> dict:
        model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for window, station_idx, y in loader:
                window, station_idx = window.to(device), station_idx.to(device)
                preds.append(model(window, station_idx).cpu().numpy())
                actuals.append(y.numpy())
        preds = np.concatenate(preds)
        actuals = np.concatenate(actuals)
        rmse = float(np.sqrt(np.mean((preds - actuals) ** 2)))
        mae = float(np.mean(np.abs(preds - actuals)))
        ss_res = float(np.sum((actuals - preds) ** 2))
        ss_tot = float(np.sum((actuals - actuals.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
        return {"rmse": rmse, "mae": mae, "r2": r2}

    val_metrics = _evaluate(val_loader)
    test_metrics = _evaluate(test_loader)

    model_path = Path(model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)

    artifacts = {
        "model_family": model_family,
        "mamba_backend": "real_mamba_ssm" if HAS_MAMBA_SSM else "pytorch_fallback",
        "seed": seed,
        "weight_decay": weight_decay,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "num_features": in_dim,
        "feature_columns": panel.feature_columns,
        "num_stations": len(panel.station_ids),
        "feature_scaler": feature_scaler,
        "date_windows": {"train": TRAIN_WINDOW, "validation": VAL_WINDOW, "test": TEST_WINDOW},
        "best_epoch": best_epoch,
        "epochs_completed": len(train_hist),
        "train_loss_history": train_hist,
        "val_loss_history": val_hist,
        "metrics": {"validation": val_metrics, "test": test_metrics},
        "model_path": str(model_path),
    }
    artifacts_path = Path(artifacts_out)
    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_path.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    return artifacts
