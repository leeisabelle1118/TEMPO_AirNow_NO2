#!/usr/bin/env python3
"""4-tier x 2-architecture ablation grid for the REAL learned GNN+Transformer /
GNN+Mamba sequence models (models/gnn_temporal.py, via train_sequence.py) --
the temporal-model analog of train_ablation_grid.py, which only ever ran the
sklearn baseline pipeline (models/gnn_transformer.py, models/gnn_mamba.py).

Tiers are prefixes of config.ACTIVE_PREDICTORS, same convention as
train_ablation_grid.py:
  15_baseline = ACTIVE_PREDICTORS[:15]
  19_merra2   = ACTIVE_PREDICTORS[:19]   (adds sp, u_1000hpa, v_1000hpa, t_1000hpa)
  25_era5     = ACTIVE_PREDICTORS[:25]   (adds d2m, tcc, u10, v10, t2m, blh)
  27_traffic  = ACTIVE_PREDICTORS[:27]   (adds road_density, traffic_aadt -- full set)

Each (tier, family) run is independent and writes to its own directory under
outputs/ablation_grid_temporal/, so this script can be launched multiple
times concurrently on different --device values (e.g. cuda:0/1/2) with
disjoint --tiers/--families subsets to parallelize across GPUs. Nothing here
touches outputs/{family} or models/{family} -- promotion is a separate,
explicit step once results are reviewed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

torch.set_num_threads(32)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.config import ACTIVE_PREDICTORS  # noqa: E402
from tempo_airnow_no2.train_sequence import train_gnn_sequence_model  # noqa: E402

DATASET_CSV = str(ROOT / "data" / "processed" / "modeling_dataframe.csv")
GRID_DIR = ROOT / "outputs" / "ablation_grid_temporal"

TIERS = [
    ("15_baseline", 15),
    ("19_merra2", 19),
    ("25_era5", 25),
    ("27_traffic", 27),
]
FAMILIES = ["gnn_transformer_temporal", "gnn_mamba_temporal"]


def run_tier(
    df: pd.DataFrame,
    family: str,
    tier_name: str,
    n_features: int,
    device: str,
    seed: int = 0,
    patience: int = 15,
) -> dict:
    predictors = list(ACTIVE_PREDICTORS)[:n_features]
    run_dir = GRID_DIR / f"{tier_name}_{family}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_out = run_dir / f"{family}.pt"
    artifacts_out = run_dir / "training_artifacts.json"

    t0 = time.time()
    artifacts = train_gnn_sequence_model(
        df=df,
        model_family=family,
        feature_columns=predictors,
        target_col="airnow_no2",
        timestamp_col="timestamp",
        station_col="station_id",
        model_out=str(model_out),
        artifacts_out=str(artifacts_out),
        patience=patience,
        seed=seed,
        device=device,
    )
    elapsed = time.time() - t0
    print(
        f"[{device}] {family} / {tier_name} / seed={seed}  n={n_features}  "
        f"backend={artifacts['mamba_backend']}  "
        f"best_epoch={artifacts['best_epoch']}  epochs={artifacts['epochs_completed']}  "
        f"val_r2={artifacts['metrics']['validation']['r2']:.4f}  "
        f"test_r2={artifacts['metrics']['test']['r2']:.4f}  "
        f"elapsed={elapsed:.0f}s",
        flush=True,
    )
    return {
        "tier": tier_name,
        "n_features": n_features,
        "family": family,
        "device": device,
        "seed": seed,
        "mamba_backend": artifacts["mamba_backend"],
        "best_epoch": artifacts["best_epoch"],
        "epochs_completed": artifacts["epochs_completed"],
        "val_r2": artifacts["metrics"]["validation"]["r2"],
        "test_r2": artifacts["metrics"]["test"]["r2"],
        "val_rmse": artifacts["metrics"]["validation"]["rmse"],
        "test_rmse": artifacts["metrics"]["test"]["rmse"],
        "elapsed_seconds": elapsed,
        "run_dir": str(run_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tiers", default="15,19,25,27", help="comma list of n_features to run")
    parser.add_argument("--families", default=",".join(FAMILIES), help="comma list of families to run")
    parser.add_argument("--seeds", default="0", help="comma list of seeds to run, e.g. '0,1,2'")
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    wanted_n = {int(x) for x in args.tiers.split(",")}
    wanted_families = args.families.split(",")
    wanted_seeds = [int(x) for x in args.seeds.split(",")]
    tiers = [(name, n) for name, n in TIERS if n in wanted_n]

    print(f"Loading {DATASET_CSV} ...", flush=True)
    df = pd.read_csv(DATASET_CSV)
    print(f"  {len(df):,} rows, {df['station_id'].nunique() if 'station_id' in df.columns else '?'} stations", flush=True)

    GRID_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for family in wanted_families:
        for tier_name, n_features in tiers:
            for seed in wanted_seeds:
                results.append(
                    run_tier(df, family, tier_name, n_features, args.device, seed=seed, patience=args.patience)
                )

    summary_path = GRID_DIR / f"summary_{args.device.replace(':', '')}_{int(time.time())}.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote summary:", summary_path, flush=True)


if __name__ == "__main__":
    main()
