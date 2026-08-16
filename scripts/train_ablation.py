#!/usr/bin/env python3
"""3-tier / 2-target ablation runner for TEMPO -> AirNow NO2.

Tiers:
  1 = baseline_target_only : predictors = [tempo_no2] only (raw satellite pixel,
      no derived features, no calendar) -- the sanity-check floor.
  2 = core_15               : predictors = the project's current 15 active
      predictors (config.ACTIVE_PREDICTORS): tempo_no2 + 5 derived TEMPO
      features + lat/lon + 7 calendar features.

Targets:
  1h    : genuine forecast -- predict NO2 one hour ahead of the input window
          (StationWindowDataset horizon=1), 24h lookback.
  daily : predict next day's station-mean NO2 from the past 7 days of daily
          means (daily_resample.resample_to_daily + horizon=1), 7-day lookback.

Architecture is fixed to GNN-Mamba Temporal (models/gnn_temporal.py) across all
runs, so the ablation isolates the effect of the feature set, not the model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.daily_resample import resample_to_daily  # noqa: E402
from tempo_airnow_no2.graph_utils import build_knn_adjacency  # noqa: E402
from tempo_airnow_no2.models.gnn_temporal import build_gnn_mamba_temporal  # noqa: E402
from tempo_airnow_no2.panel_data import build_station_time_panel, standardize_panel_features  # noqa: E402
from tempo_airnow_no2.sequence_dataset import StationWindowDataset  # noqa: E402
from tempo_airnow_no2.splits import STRICT_SPLIT_WINDOWS  # noqa: E402

TIER1_PREDICTORS = ["tempo_no2"]
TIER2_PREDICTORS = [
    "tempo_no2",
    "tempo_no2_lag_1",
    "tempo_no2_lag_3",
    "tempo_no2_roll_mean_3",
    "tempo_no2_roll_std_3",
    "tempo_no2_delta_prev",
    "latitude",
    "longitude",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "month",
    "season",
    "doy_sin",
    "doy_cos",
]

TIER_NAMES = {1: "baseline", 2: "core15"}


def build_run_config(tier: int, target: str) -> dict:
    predictors = TIER1_PREDICTORS if tier == 1 else TIER2_PREDICTORS
    if target == "1h":
        return {"predictors": predictors, "freq": "1h", "seq_len": 24, "horizon": 1}
    if target == "daily":
        return {"predictors": predictors, "freq": "1D", "seq_len": 7, "horizon": 1}
    raise ValueError(f"Unknown target {target!r}, must be '1h' or 'daily'")


def run_experiment(
    df: pd.DataFrame,
    tier: int,
    target: str,
    run_dir: Path,
    hidden_dim: int = 64,
    batch_size: int = 64,
    max_epochs: int = 500,
    patience: int = 15,
    lr: float = 1e-3,
    device: str = "cuda",
) -> dict:
    cfg = build_run_config(tier, target)
    run_df = resample_to_daily(df) if target == "daily" else df

    panel = build_station_time_panel(
        df=run_df,
        feature_columns=cfg["predictors"],
        target_col="airnow_no2",
        station_col="station_id",
        timestamp_col="timestamp",
        freq=cfg["freq"],
    )
    panel, feature_scaler = standardize_panel_features(panel, *STRICT_SPLIT_WINDOWS["train"])
    adjacency = torch.from_numpy(build_knn_adjacency(panel.station_coords, k=5)).to(device)

    train_ds = StationWindowDataset(panel, *STRICT_SPLIT_WINDOWS["train"], seq_len=cfg["seq_len"], horizon=cfg["horizon"])
    val_ds = StationWindowDataset(panel, *STRICT_SPLIT_WINDOWS["validation"], seq_len=cfg["seq_len"], horizon=cfg["horizon"])
    test_ds = StationWindowDataset(panel, *STRICT_SPLIT_WINDOWS["test"], seq_len=cfg["seq_len"], horizon=cfg["horizon"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    in_dim = panel.features.shape[-1]
    model = build_gnn_mamba_temporal(in_dim, adjacency, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    epochs_completed = 0
    t0 = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_sq = []
        for window, station_idx, y in train_loader:
            window, station_idx, y = window.to(device), station_idx.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(window, station_idx)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_sq.append(loss.item())
        train_rmse = float(np.sqrt(np.mean(train_sq)))

        model.eval()
        val_sq = []
        with torch.no_grad():
            for window, station_idx, y in val_loader:
                window, station_idx, y = window.to(device), station_idx.to(device), y.to(device)
                val_sq.append(loss_fn(model(window, station_idx), y).item())
        val_rmse = float(np.sqrt(np.mean(val_sq)))
        epochs_completed = epoch

        improved = val_rmse < best_val_rmse
        if improved:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        marker = " *" if improved else ""
        print(
            f"  [{run_dir.name}] epoch {epoch:>4} train_rmse={train_rmse:.4f} "
            f"val_rmse={val_rmse:.4f} best={best_epoch}{marker}",
            flush=True,
        )
        if no_improve >= patience:
            print(f"  [{run_dir.name}] early stop at epoch {epoch}", flush=True)
            break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)

    def _predict(loader, ds) -> pd.DataFrame:
        model.eval()
        rows = []
        cursor = 0
        with torch.no_grad():
            for window, station_idx, y in loader:
                bsz = window.shape[0]
                pred = model(window.to(device), station_idx.to(device)).cpu().numpy()
                y_np = y.numpy()
                for i in range(bsz):
                    t_end, s_idx = ds.samples[cursor + i]
                    ts = panel.timestamps[t_end + ds.horizon]
                    rows.append(
                        {
                            "timestamp": ts,
                            "station_id": panel.station_ids[s_idx],
                            "latitude": float(panel.station_coords[s_idx, 0]),
                            "longitude": float(panel.station_coords[s_idx, 1]),
                            "y_true": float(y_np[i]),
                            "y_pred": float(pred[i]),
                        }
                    )
                cursor += bsz
        return pd.DataFrame(rows)

    val_preds = _predict(val_loader, val_ds)
    test_preds = _predict(test_loader, test_ds)

    def _metrics(preds: pd.DataFrame) -> dict:
        y_true = preds["y_true"].to_numpy()
        y_pred = preds["y_pred"].to_numpy()
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
        return {"rmse": rmse, "mae": mae, "r2": r2, "n": int(len(preds))}

    val_metrics = _metrics(val_preds)
    test_metrics = _metrics(test_preds)

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    test_preds.to_parquet(run_dir / "predictions.parquet", index=False)

    result = {
        "tier": tier,
        "tier_name": TIER_NAMES[tier],
        "target": target,
        "predictors": cfg["predictors"],
        "seq_len": cfg["seq_len"],
        "horizon": cfg["horizon"],
        "num_stations": len(panel.station_ids),
        "best_epoch": best_epoch,
        "epochs_completed": epochs_completed,
        "train_seconds": elapsed,
        "metrics": {"validation": val_metrics, "test": test_metrics},
        "model_path": str(run_dir / "model.pt"),
        "predictions_path": str(run_dir / "predictions.parquet"),
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="3-tier / 2-target ablation for TEMPO->AirNow NO2.")
    parser.add_argument("--dataset-csv", default=str(ROOT / "data/processed/modeling_dataframe.csv"))
    parser.add_argument("--tiers", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    parser.add_argument("--targets", nargs="+", default=["1h", "daily"], choices=["1h", "daily"])
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    print(f"Loading {args.dataset_csv} ...", flush=True)
    df = pd.read_csv(args.dataset_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    print(f"  {len(df):,} rows, {df['station_id'].nunique()} stations", flush=True)

    out_root = ROOT / "outputs" / "runs"
    results_csv = ROOT / "outputs" / "results" / "results_table.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for tier in args.tiers:
        for target in args.targets:
            name = f"tier{tier}_{TIER_NAMES[tier]}_{target}"
            run_dir = out_root / name
            print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
            result = run_experiment(
                df,
                tier,
                target,
                run_dir,
                max_epochs=args.max_epochs,
                patience=args.patience,
                device=device,
            )
            row = {
                "tier": tier,
                "tier_name": TIER_NAMES[tier],
                "target": target,
                "r2": result["metrics"]["test"]["r2"],
                "rmse": result["metrics"]["test"]["rmse"],
                "mae": result["metrics"]["test"]["mae"],
                "n_test": result["metrics"]["test"]["n"],
                "train_seconds": round(result["train_seconds"], 1),
                "best_epoch": result["best_epoch"],
                "notes": f"{len(result['predictors'])} predictors, horizon={result['horizon']}, seq_len={result['seq_len']}",
            }
            all_rows.append(row)
            pd.DataFrame(all_rows).to_csv(results_csv, index=False)
            print(f"  -> {name}: R2={row['r2']:.4f} RMSE={row['rmse']:.4f} MAE={row['mae']:.4f} ({row['train_seconds']:.0f}s)", flush=True)

    print("\nAll runs complete:")
    print(pd.DataFrame(all_rows).to_string(index=False))


if __name__ == "__main__":
    main()
