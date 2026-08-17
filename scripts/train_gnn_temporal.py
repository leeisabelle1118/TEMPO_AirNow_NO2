#!/usr/bin/env python3
"""Train the real GNN+Transformer / GNN+Mamba spatio-temporal sequence models
(tempo_airnow_no2.train_sequence.train_gnn_sequence_model) on real TEMPO/AirNow
data, as opposed to scripts/smoke_test_gnn_temporal.py's synthetic shape-check.

Uses the same feature schema and strict chronological split windows as the
sklearn baseline pipeline (scripts/train.py / models/gnn_transformer.py /
models/gnn_mamba.py) so results are comparable, but trains the learned-GCN +
Transformer/Mamba sequence models from models/gnn_temporal.py instead.
"""
from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import torch

# Benchmarked on real data: throughput holds flat (~220-260 rows/s) regardless
# of thread count or batch size, so the GCN/attention forward-backward is the
# bottleneck, not per-op scheduling. Letting torch default to all 192 cores
# causes thread-contention thrashing (observed: 15+ min with zero progress);
# a modest cap avoids that without giving up any real throughput.
torch.set_num_threads(32)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.train_sequence import (  # noqa: E402
    SUPPORTED_SEQUENCE_MODEL_FAMILIES,
    train_gnn_sequence_model,
)

_DEFAULT_DATASET_CSV = str(ROOT / "data/processed/modeling_dataframe.csv")

FEATURE_COLUMNS = [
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


def main() -> None:
    parser = ArgumentParser(description="Train GNN-Transformer/GNN-Mamba sequence models on real data.")
    parser.add_argument("--dataset-csv", default=_DEFAULT_DATASET_CSV)
    parser.add_argument("--target-col", default="airnow_no2")
    parser.add_argument("--timestamp-col", default="timestamp")
    parser.add_argument("--station-col", default="station_id")
    parser.add_argument(
        "--model-family",
        choices=SUPPORTED_SEQUENCE_MODEL_FAMILIES,
        default=None,
        help="Train a single family; omit to train both sequentially.",
    )
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    families = [args.model_family] if args.model_family else list(SUPPORTED_SEQUENCE_MODEL_FAMILIES)

    print(f"Loading {args.dataset_csv} ...")
    df = pd.read_csv(args.dataset_csv)
    print(f"  {len(df):,} rows, {df[args.station_col].nunique()} stations")

    for family in families:
        print(f"\n{'='*70}\n  {family}\n{'='*70}")
        artifacts = train_gnn_sequence_model(
            df=df,
            model_family=family,
            feature_columns=FEATURE_COLUMNS,
            target_col=args.target_col,
            timestamp_col=args.timestamp_col,
            station_col=args.station_col,
            model_out=str(ROOT / f"models/{family}/{family}.pt"),
            artifacts_out=str(ROOT / f"outputs/{family}/training_artifacts.json"),
            seq_len=args.seq_len,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
            lr=args.lr,
        )
        print(
            f"\n{family} done — best_epoch={artifacts['best_epoch']} "
            f"val_r2={artifacts['metrics']['validation']['r2']:.4f} "
            f"test_r2={artifacts['metrics']['test']['r2']:.4f}"
        )


if __name__ == "__main__":
    main()
