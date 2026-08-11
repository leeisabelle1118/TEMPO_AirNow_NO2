#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.model_families import SUPPORTED_MODEL_FAMILIES
from tempo_airnow_no2.training import train_model_from_csv
from tempo_airnow_no2.evaluation import evaluate_from_artifacts

# Sequential execution order: GNN-Transformer first, then GNN-Mamba
_SEQUENTIAL_FAMILIES = ["gnn_transformer", "gnn_mamba"]

_DEFAULT_DATASET_CSV = str(ROOT / "data/processed/modeling_dataframe.csv")


def _print_metrics(label: str, metrics: dict) -> None:
    print(f"{label} metrics:")
    for k, v in metrics.items():
        rendered = "null" if v is None else f"{v:.4f}"
        print(f"  {k}: {rendered}")


def _train_and_evaluate(
    model_family: str,
    dataset_csv: str,
    target_col: str,
    timestamp_col: str,
    max_iter: int,
    patience: int,
    loss_type: str,
    alpha: float,
    plot_prefix: str,
    model_out: str | None = None,
    artifacts_out: str | None = None,
    outputs_dir: str | None = None,
    trial_num: int | None = None,
) -> dict:
    """Train one model family then run full evaluation with plot export."""
    resolved_model_out = model_out or str(
        ROOT / f"models/{model_family}/{model_family}.joblib"
    )
    resolved_artifacts_out = artifacts_out or str(
        ROOT / f"outputs/{model_family}/training_artifacts.json"
    )
    resolved_outputs_dir = outputs_dir or str(ROOT / f"outputs/{model_family}")

    print(f"\nTraining {model_family}  trial={trial_num}  max_iter={max_iter}  patience={patience}\n")

    artifacts = train_model_from_csv(
        dataset_csv=dataset_csv,
        model_family=model_family,
        model_out=resolved_model_out,
        artifacts_out=resolved_artifacts_out,
        target_col=target_col,
        timestamp_col=timestamp_col,
        max_iter=max_iter,
        patience=patience,
        loss_type=loss_type,
        alpha=alpha,
        trial_num=trial_num,
    )

    _print_metrics("Validation", artifacts["metrics"]["validation"])
    _print_metrics("Test", artifacts["metrics"]["test"])
    best_iter = artifacts["training"]["best_iteration"]
    print(f"Best iteration: {best_iter}  Features used: {artifacts['num_features']}")
    print(f"Model saved:    {resolved_model_out}")

    # Restore best checkpoint and run full evaluation with diagnostic plots
    print(f"\nEvaluating {model_family}  plot_prefix={plot_prefix!r}\n")
    eval_result = evaluate_from_artifacts(
        dataset_csv=dataset_csv,
        model_path=resolved_model_out,
        artifacts_path=resolved_artifacts_out,
        outputs_dir=resolved_outputs_dir,
        expected_model_family=model_family,
        run_diagnostics=True,
        plot_prefix=plot_prefix,
    )

    diag = eval_result.get("diagnostics", {})
    for key in ("timeseries_plot", "scatter_plot", "residuals_plot"):
        if key in diag:
            print(f"  {key.replace('_', ' ').title()}: {diag[key]}")

    return {"training": artifacts, "evaluation": eval_result}


def run_sequential(
    dataset_csv: str = _DEFAULT_DATASET_CSV,
    max_iter: int = 500,
    patience: int = 15,
    plot_prefix: str = "3_",
    target_col: str = "airnow_no2",
    timestamp_col: str = "timestamp",
    loss_type: str = "mse",
    alpha: float = 1.0,
) -> None:
    """Train and evaluate gnn_transformer then gnn_mamba with identical parameters."""
    print(f"\n{'='*70}")
    print("Sequential backbone training: gnn_transformer → gnn_mamba")
    print(f"  dataset_csv : {dataset_csv}")
    print(f"  max_iter    : {max_iter}")
    print(f"  patience    : {patience}")
    print(f"  plot_prefix : {plot_prefix!r}")
    print(f"{'='*70}\n")

    for model_family in _SEQUENTIAL_FAMILIES:
        print(f"\n{'─'*70}")
        print(f"  [{_SEQUENTIAL_FAMILIES.index(model_family) + 1}/{len(_SEQUENTIAL_FAMILIES)}]  {model_family.upper()}")
        print(f"{'─'*70}")
        _train_and_evaluate(
            model_family=model_family,
            dataset_csv=dataset_csv,
            target_col=target_col,
            timestamp_col=timestamp_col,
            max_iter=max_iter,
            patience=patience,
            loss_type=loss_type,
            alpha=alpha,
            plot_prefix=plot_prefix,
        )

    print(f"\n{'='*70}")
    print("Sequential run complete.")
    print(f"  gnn_transformer outputs : {ROOT / 'outputs/gnn_transformer'}")
    print(f"  gnn_mamba outputs       : {ROOT / 'outputs/gnn_mamba'}")
    print(f"  Trials log              : {ROOT / 'outputs/trials_log.json'}")
    print(f"{'='*70}\n")


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Train one or both model families with strict fixed date split. "
            "Use --run-all to train gnn_transformer then gnn_mamba sequentially."
        )
    )
    parser.add_argument(
        "--dataset-csv",
        default=_DEFAULT_DATASET_CSV,
        help="Modeling dataframe CSV path",
    )
    parser.add_argument("--target-col", default="airnow_no2", help="Target column")
    parser.add_argument("--timestamp-col", default="timestamp", help="Timestamp column")
    parser.add_argument(
        "--model-family",
        choices=SUPPORTED_MODEL_FAMILIES,
        default=None,
        help="Model family to train (gnn_transformer, gnn_mamba); omit with --run-all",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Train and evaluate gnn_transformer then gnn_mamba sequentially",
    )
    parser.add_argument(
        "--model-out",
        default=None,
        help="Output path for trained model (single-family mode only)",
    )
    parser.add_argument(
        "--artifacts-out",
        default=None,
        help="Output path for split/feature/metrics artifacts (single-family mode only)",
    )
    parser.add_argument(
        "--max-iter",
        "--max_iter",
        type=int,
        default=500,
        help="Maximum training iterations (default: 500)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early-stopping patience: iterations without val RMSE improvement (default: 15)",
    )
    parser.add_argument(
        "--loss-type",
        choices=["mse", "weighted_mse", "huber"],
        default="mse",
        help="Loss function: mse (default), weighted_mse, or huber",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Weighting exponent for weighted_mse loss (default: 1.0)",
    )
    parser.add_argument(
        "--plot-prefix",
        default="3_",
        help="Prefix for exported evaluation plot filenames (default: 3_)",
    )
    parser.add_argument(
        "--trial-num",
        type=int,
        default=None,
        help="Trial number label stored in artifacts and trials_log.json",
    )
    args = parser.parse_args()

    if args.run_all:
        run_sequential(
            dataset_csv=args.dataset_csv,
            max_iter=args.max_iter,
            patience=args.patience,
            plot_prefix=args.plot_prefix,
            target_col=args.target_col,
            timestamp_col=args.timestamp_col,
            loss_type=args.loss_type,
            alpha=args.alpha,
        )
        return

    if args.model_family is None:
        parser.error("--model-family is required unless --run-all is specified.")

    _train_and_evaluate(
        model_family=args.model_family,
        dataset_csv=args.dataset_csv,
        target_col=args.target_col,
        timestamp_col=args.timestamp_col,
        max_iter=args.max_iter,
        patience=args.patience,
        loss_type=args.loss_type,
        alpha=args.alpha,
        plot_prefix=args.plot_prefix,
        model_out=args.model_out,
        artifacts_out=args.artifacts_out,
        trial_num=args.trial_num,
    )

    print(f"Trial log: {ROOT / 'outputs' / 'trials_log.json'}")


if __name__ == "__main__":
    main()
