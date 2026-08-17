#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.evaluation import evaluate_from_artifacts
from tempo_airnow_no2.model_families import SUPPORTED_MODEL_FAMILIES


def main() -> None:
    parser = ArgumentParser(description="Evaluate one model family on validation/test splits.")
    parser.add_argument(
        "--dataset-csv",
        default=str(ROOT / "data/processed/modeling_dataframe.csv"),
        help="Modeling dataframe CSV path",
    )
    parser.add_argument(
        "--model-family",
        choices=SUPPORTED_MODEL_FAMILIES,
        required=True,
        help="Model family to evaluate (gnn_transformer, gnn_mamba)",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to trained model",
    )
    parser.add_argument(
        "--artifacts-path",
        default=None,
        help="Path to training artifacts JSON",
    )
    parser.add_argument(
        "--outputs-dir",
        default=None,
        help="Directory to write evaluation metrics and prediction files",
    )
    parser.add_argument(
        "--plot-prefix",
        default="3_",
        help="Prefix for exported evaluation plot filenames (default: 3_)",
    )
    args = parser.parse_args()

    model_path = args.model_path or str(
        ROOT / f"models/{args.model_family}/{args.model_family}.joblib"
    )
    artifacts_path = args.artifacts_path or str(
        ROOT / f"outputs/{args.model_family}/training_artifacts.json"
    )
    outputs_dir = args.outputs_dir or str(ROOT / f"outputs/{args.model_family}")

    result = evaluate_from_artifacts(
        dataset_csv=args.dataset_csv,
        model_path=model_path,
        artifacts_path=artifacts_path,
        outputs_dir=outputs_dir,
        expected_model_family=args.model_family,
        plot_prefix=args.plot_prefix,
    )

    print("Validation metrics:")
    for k, v in result["metrics"]["validation"].items():
        rendered = "null" if v is None else f"{v:.4f}"
        print(f"  {k}: {rendered}")
    print("Test metrics:")
    for k, v in result["metrics"]["test"].items():
        rendered = "null" if v is None else f"{v:.4f}"
        print(f"  {k}: {rendered}")
    print(f"Model family: {args.model_family}")
    print(f"Metrics: {Path(outputs_dir) / 'evaluation_metrics.json'}")
    print(f"Validation predictions: {Path(outputs_dir) / 'predictions_validation.csv'}")
    print(f"Test predictions: {Path(outputs_dir) / 'predictions_test.csv'}")
    if "diagnostics" in result:
        d = result["diagnostics"]
        print(f"Feature importance JSON:         {d['feature_importance_json']}")
        print(f"Feature importance plot:         {d['feature_importance_plot']}")
        print(f"Predictor importance table:      {d['predictor_importance_table']}")
        print(f"Feature inventory plot:          {d['feature_inventory_plot']}")
        print(f"Data sources plot:               {d['data_sources_plot']}")
        for k in ("timeseries_plot", "scatter_plot", "residuals_plot"):
            if k in d:
                print(f"{k.replace('_', ' ').title()}: {d[k]}")


if __name__ == "__main__":
    main()
