#!/usr/bin/env python3
"""Train the TEMPO+calendar ARIMAX baseline: one SARIMAX(order) per station,
airnow_no2 as the endogenous series, tempo_no2 plus the raw calendar columns
(hour_of_day, day_of_week, is_weekend, month, season, doy_sin, doy_cos) as
exogenous regressors. Kept separate from the GNN model families -- no
spatial graph, no engineered lag/meteorology features.

Usage:
    python scripts/train_arima.py                       # full run, all stations
    python scripts/train_arima.py --max-stations 5       # quick smoke run
    python scripts/train_arima.py --order 1,1,1
    python scripts/train_arima.py --exog-cols tempo_no2  # TEMPO-only, previous behavior
"""
from __future__ import annotations

import json
import sys
import warnings
from argparse import ArgumentParser
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.evaluation import (
    plot_residuals_over_time,
    plot_scatter_actual_vs_pred,
    plot_timeseries_predictions,
)
from tempo_airnow_no2.splits import STRICT_SPLIT_WINDOWS, split_by_date_ranges

from tempo_airnow_no2.models.arima import (
    DEFAULT_EXOG_COLS,
    DEFAULT_MAXITER,
    DEFAULT_MIN_TRAIN_OBS,
    DEFAULT_ORDER,
    build_station_series,
    fit_and_forecast_station,
    regression_metrics,
)

MODEL_FAMILY = "arima"
_DEFAULT_DATASET_CSV = str(ROOT / "data/processed/modeling_dataframe.csv")


def _parse_order(text: str) -> tuple[int, int, int]:
    parts = tuple(int(p) for p in text.split(","))
    if len(parts) != 3:
        raise ValueError(f"--order must be 'p,d,q', got {text!r}")
    return parts  # type: ignore[return-value]


def _annotate(pred_df: pd.DataFrame, series, target_col: str, timestamp_col: str) -> pd.DataFrame:
    out = pred_df.rename(columns={target_col: "y_true"}).copy()
    out["latitude"] = series.latitude
    out["longitude"] = series.longitude
    out[timestamp_col] = pd.to_datetime(out[timestamp_col], utc=True)
    return out[[timestamp_col, "y_true", "y_pred", "latitude", "longitude"]]


def run(
    dataset_csv: str,
    target_col: str,
    exog_cols: list[str],
    station_col: str,
    timestamp_col: str,
    order: tuple[int, int, int],
    min_train_obs: int,
    maxiter: int,
    max_stations: int | None,
    model_out: str,
    outputs_dir: str,
    plot_prefix: str,
) -> dict:
    df = pd.read_csv(dataset_csv)
    split = split_by_date_ranges(df, timestamp_col=timestamp_col, windows=STRICT_SPLIT_WINDOWS)

    stations = build_station_series(
        split=split,
        station_col=station_col,
        timestamp_col=timestamp_col,
        target_col=target_col,
        exog_cols=exog_cols,
        min_train_obs=min_train_obs,
    )
    if max_stations is not None:
        stations = stations[:max_stations]
    if not stations:
        raise ValueError("No stations had enough train coverage to fit an ARIMAX model.")

    print(f"Fitting per-station ARIMAX(order={order}, exog={exog_cols}) on {len(stations)} stations...")

    fitted_models: dict[str, object] = {}
    val_rows: list[pd.DataFrame] = []
    test_rows: list[pd.DataFrame] = []
    failed: list[str] = []

    for i, series in enumerate(stations, start=1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results, exog_mean, exog_std, val_out, test_out = fit_and_forecast_station(
                    series=series, target_col=target_col, exog_cols=exog_cols, order=order,
                    maxiter=maxiter,
                )
        except Exception as exc:  # noqa: BLE001 -- per-station fit is best-effort
            failed.append(series.station_id)
            print(f"  [{i}/{len(stations)}] {series.station_id}: FAILED ({exc})")
            continue

        fitted_models[series.station_id] = {
            "results": results,
            "exog_mean": exog_mean,
            "exog_std": exog_std,
            "latitude": series.latitude,
            "longitude": series.longitude,
        }
        if not val_out.empty:
            val_rows.append(_annotate(val_out, series, target_col, timestamp_col))
        if not test_out.empty:
            test_rows.append(_annotate(test_out, series, target_col, timestamp_col))
        if i % 25 == 0 or i == len(stations):
            print(f"  [{i}/{len(stations)}] stations fit")

    if failed:
        shown = failed[:10]
        suffix = "..." if len(failed) > 10 else ""
        print(f"  {len(failed)} station(s) failed to fit and were skipped: {shown}{suffix}")

    val_df = pd.concat(val_rows, ignore_index=True) if val_rows else pd.DataFrame()
    test_df = pd.concat(test_rows, ignore_index=True) if test_rows else pd.DataFrame()
    if val_df.empty or test_df.empty:
        raise ValueError("ARIMAX produced no validation/test predictions -- check date coverage.")

    outputs_path = Path(outputs_dir)
    outputs_path.mkdir(parents=True, exist_ok=True)
    val_csv = outputs_path / "predictions_validation.csv"
    test_csv = outputs_path / "predictions_test.csv"
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    metrics = {
        "validation": regression_metrics(val_df["y_true"].to_numpy(), val_df["y_pred"].to_numpy()),
        "test": regression_metrics(test_df["y_true"].to_numpy(), test_df["y_pred"].to_numpy()),
    }
    print("Validation metrics:", metrics["validation"])
    print("Test metrics:", metrics["test"])

    model_path = Path(model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_family": MODEL_FAMILY,
            "order": order,
            "target_column": target_col,
            "exog_columns": exog_cols,
            "station_column": station_col,
            "timestamp_column": timestamp_col,
            "station_models": fitted_models,
        },
        model_path,
    )
    print(f"Model saved: {model_path}")

    result = {
        "model_family": MODEL_FAMILY,
        "order": list(order),
        "target_column": target_col,
        "exog_columns": exog_cols,
        "num_stations_fit": len(fitted_models),
        "num_stations_failed": len(failed),
        "row_counts": {"validation": int(len(val_df)), "test": int(len(test_df))},
        "metrics": metrics,
        "predictions": {"validation": str(val_csv), "test": str(test_csv)},
    }

    ts_plot = plot_timeseries_predictions(
        pred_csv=test_csv, model_family=MODEL_FAMILY, outputs_dir=outputs_path,
        timestamp_col=timestamp_col, plot_prefix=plot_prefix,
    )
    scatter_plot = plot_scatter_actual_vs_pred(
        val_csv=val_csv, test_csv=test_csv, model_family=MODEL_FAMILY,
        outputs_dir=outputs_path, plot_prefix=plot_prefix,
    )
    residuals_plot = plot_residuals_over_time(
        val_csv=val_csv, test_csv=test_csv, model_family=MODEL_FAMILY,
        outputs_dir=outputs_path, timestamp_col=timestamp_col, plot_prefix=plot_prefix,
    )
    result["diagnostics"] = {
        "timeseries_plot": str(ts_plot),
        "scatter_plot": str(scatter_plot),
        "residuals_plot": str(residuals_plot),
    }

    (outputs_path / "evaluation_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8",
    )
    return result


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Fit a per-station TEMPO+calendar ARIMAX baseline "
            "(airnow_no2 ~ tempo_no2 + calendar columns), separate from the GNN model families."
        )
    )
    parser.add_argument("--dataset-csv", default=_DEFAULT_DATASET_CSV)
    parser.add_argument("--target-col", default="airnow_no2")
    parser.add_argument(
        "--exog-cols", default=",".join(DEFAULT_EXOG_COLS),
        help="Comma-separated exogenous regressor columns (default: tempo_no2 + calendar columns)",
    )
    parser.add_argument("--station-col", default="station_id")
    parser.add_argument("--timestamp-col", default="timestamp")
    parser.add_argument(
        "--order", default=",".join(str(x) for x in DEFAULT_ORDER),
        help="ARIMA (p,d,q), comma-separated (default: 2,1,1)",
    )
    parser.add_argument("--min-train-obs", type=int, default=DEFAULT_MIN_TRAIN_OBS)
    parser.add_argument(
        "--maxiter", type=int, default=DEFAULT_MAXITER,
        help="MLE optimizer iteration budget (default: 200; more exog columns need more)",
    )
    parser.add_argument(
        "--max-stations", type=int, default=None,
        help="Cap the number of stations fit (useful for a quick smoke run)",
    )
    parser.add_argument("--model-out", default=str(ROOT / "models/arima/arima.joblib"))
    parser.add_argument("--outputs-dir", default=str(ROOT / "outputs/arima"))
    parser.add_argument("--plot-prefix", default="")
    args = parser.parse_args()

    run(
        dataset_csv=args.dataset_csv,
        target_col=args.target_col,
        exog_cols=[c.strip() for c in args.exog_cols.split(",") if c.strip()],
        station_col=args.station_col,
        timestamp_col=args.timestamp_col,
        order=_parse_order(args.order),
        min_train_obs=args.min_train_obs,
        maxiter=args.maxiter,
        max_stations=args.max_stations,
        model_out=args.model_out,
        outputs_dir=args.outputs_dir,
        plot_prefix=args.plot_prefix,
    )


if __name__ == "__main__":
    main()
