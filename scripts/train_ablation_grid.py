#!/usr/bin/env python3
"""Full 4-tier x 2-model feature-ablation grid, trained through the exact same
production pipeline (training.train_model_from_csv / evaluation.evaluate_from_artifacts,
sklearn HistGradientBoostingRegressor for gnn_mamba / MLPRegressor for
gnn_transformer) that produced outputs/gnn_mamba and outputs/gnn_transformer.

Every cell in this grid goes through that one pipeline, so all 8 results are
directly comparable -- unlike an earlier mix-up where a plot was accidentally
sourced from a completely different training implementation (train_ablation.py's
separate PyTorch GNN-Mamba-Temporal model) that happened to share a similar name.

Tiers are prefixes of config.ACTIVE_PREDICTORS, which is already ordered
baseline -> +MERRA2 -> +ERA5 -> +traffic:
  15 baseline    = ACTIVE_PREDICTORS[:15]
  19 (+MERRA2)   = ACTIVE_PREDICTORS[:19]   (adds sp, u_1000hpa, v_1000hpa, t_1000hpa)
  25 (+ERA5)     = ACTIVE_PREDICTORS[:25]   (adds d2m, tcc, u10, v10, t2m, blh)
  27 (+traffic)  = ACTIVE_PREDICTORS[:27]   (adds road_density, traffic_aadt --
                   this is the full list, i.e. the current config.py production set)

Before touching anything, the current outputs/{family} and models/{family}
directories are copied to outputs/_backups/pre_ablation_grid_<timestamp>/.
The 27-tier run for each family is then promoted to replace outputs/{family}
and models/{family}, since 27 features is the *current* config.py production
schema (outputs/gnn_mamba on disk before this script was a stale 15-feature
checkpoint saved before MERRA2/ERA5/traffic were added to ACTIVE_PREDICTORS).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2 import training as training_mod  # noqa: E402
from tempo_airnow_no2.config import ACTIVE_PREDICTORS  # noqa: E402
from tempo_airnow_no2.evaluation import evaluate_from_artifacts  # noqa: E402

DATASET_CSV = str(ROOT / "data" / "processed" / "modeling_dataframe.csv")
TIERS = [
    ("15_baseline", 15),
    ("19_merra2", 19),
    ("25_era5", 25),
    ("27_traffic", 27),
]
FAMILIES = ["gnn_transformer", "gnn_mamba"]
GRID_DIR = ROOT / "outputs" / "ablation_grid"


def backup_current(family: str, backup_root: Path) -> None:
    out_src = ROOT / "outputs" / family
    model_src = ROOT / "models" / family
    if out_src.exists():
        shutil.copytree(out_src, backup_root / "outputs" / family)
    if model_src.exists():
        shutil.copytree(model_src, backup_root / "models" / family)


def run_tier(family: str, tier_name: str, n_features: int, full_diagnostics: bool) -> dict:
    predictors = list(ACTIVE_PREDICTORS)[:n_features]
    training_mod.ACTIVE_PREDICTORS = predictors
    try:
        run_dir = GRID_DIR / f"{tier_name}_{family}"
        run_dir.mkdir(parents=True, exist_ok=True)
        model_out = run_dir / f"{family}.joblib"
        artifacts_out = run_dir / "training_artifacts.json"

        t0 = time.time()
        artifacts = training_mod.train_model_from_csv(
            dataset_csv=DATASET_CSV,
            model_family=family,
            model_out=str(model_out),
            artifacts_out=str(artifacts_out),
            max_iter=500,
            patience=15,
        )
        elapsed = time.time() - t0
        print(
            f"[{family} / {tier_name}] n={n_features} trained in {elapsed:.0f}s  "
            f"val_r2={artifacts['metrics']['validation']['r2']:.4f}  "
            f"test_r2={artifacts['metrics']['test']['r2']:.4f}",
            flush=True,
        )

        result = {
            "tier": tier_name,
            "n_features": n_features,
            "model": family,
            "val_r2": artifacts["metrics"]["validation"]["r2"],
            "test_r2": artifacts["metrics"]["test"]["r2"],
            "val_rmse": artifacts["metrics"]["validation"]["rmse"],
            "test_rmse": artifacts["metrics"]["test"]["rmse"],
            "elapsed_seconds": elapsed,
            "run_dir": str(run_dir),
        }

        if full_diagnostics:
            evaluate_from_artifacts(
                dataset_csv=DATASET_CSV,
                model_path=str(model_out),
                artifacts_path=str(artifacts_out),
                outputs_dir=str(run_dir),
                expected_model_family=family,
                run_diagnostics=True,
                plot_prefix="3_",
            )
        return result
    finally:
        training_mod.ACTIVE_PREDICTORS = list(ACTIVE_PREDICTORS)


def promote(family: str, tier_run_dir: Path) -> None:
    """Replace outputs/{family} and models/{family} with the 27-tier grid run."""
    out_dst = ROOT / "outputs" / family
    model_dst = ROOT / "models" / family
    if out_dst.exists():
        shutil.rmtree(out_dst)
    shutil.copytree(tier_run_dir, out_dst)
    model_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(tier_run_dir / f"{family}.joblib", model_dst / f"{family}.joblib")


def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = ROOT / "outputs" / "_backups" / f"pre_ablation_grid_{ts}"
    backup_root.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        backup_current(family, backup_root)
    print(f"Backed up current outputs/ and models/ for {FAMILIES} to {backup_root}", flush=True)

    results = []
    for family in FAMILIES:
        for tier_name, n_features in TIERS:
            full_diag = n_features == 27
            results.append(run_tier(family, tier_name, n_features, full_diag))

    GRID_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = GRID_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote grid summary:", summary_path, flush=True)

    for family in FAMILIES:
        tier_dir = GRID_DIR / f"27_traffic_{family}"
        promote(family, tier_dir)
        print(f"Promoted {tier_dir} -> outputs/{family}, models/{family}", flush=True)

    print("Backup root:", backup_root, flush=True)


if __name__ == "__main__":
    main()
