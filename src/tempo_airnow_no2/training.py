import copy
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline as SKPipeline

# HGBR does not expose a 'huber' loss in any current sklearn release; map to absolute_error
_HGBR_HUBER_LOSS: str = "absolute_error"

from .baseline import DEFAULT_TARGET_COL, prepare_baseline_xy
from .config import ACTIVE_PREDICTORS, engineer_cyclical_features
from .data_loading import DEFAULT_TIME_COL
from .models import build_model
from .splits import STRICT_SPLIT_WINDOWS, split_by_date_ranges

_TRIALS_LOG_NAME = "trials_log.json"


class WeightedMSELoss:
    """Numpy-based weighted MSE: weight_i = 1 + alpha * (y_i / max(train_mean, 1)).

    For HistGradientBoostingRegressor: call sample_weights(y_train) and pass to fit().
    For MLPRegressor: replaces the checkpoint monitoring metric (no sklearn sample-weight API).
    alpha=0 reproduces plain MSE/RMSE for full backward compatibility.
    """

    def __init__(self, alpha: float = 1.0, train_mean: float = 1.0):
        self.alpha = alpha
        self._denom = max(float(train_mean), 1.0)

    def sample_weights(self, y: np.ndarray) -> np.ndarray:
        return 1.0 + self.alpha * (np.asarray(y, dtype=float) / self._denom)

    def weighted_rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        w = self.sample_weights(np.asarray(y_true, dtype=float))
        wmse = float(np.average((np.asarray(y_true) - np.asarray(y_pred)) ** 2, weights=w))
        return float(np.sqrt(wmse))


def split_chronological_months(
    modeling_df: pd.DataFrame,
    timestamp_col: str = DEFAULT_TIME_COL,
) -> dict[str, pd.DataFrame]:
    """Backward-compatible wrapper for strict reusable date-range split."""
    split = split_by_date_ranges(
        modeling_df=modeling_df,
        timestamp_col=timestamp_col,
        windows=STRICT_SPLIT_WINDOWS,
    )
    return {
        "train": split["train"],
        "validation": split["validation"],
        "test": split["test"],
        "windows": split["windows"],
    }


def train_baseline_chronological(
    modeling_df: pd.DataFrame,
    model_out: str | Path,
    artifacts_out: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
    timestamp_col: str = DEFAULT_TIME_COL,
) -> dict:
    """Backward-compatible entry point — delegates to GNN-Transformer."""
    return train_gnn_transformer_chronological(
        modeling_df=modeling_df,
        model_out=model_out,
        artifacts_out=artifacts_out,
        target_col=target_col,
        timestamp_col=timestamp_col,
    )


def train_gnn_transformer_chronological(
    modeling_df: pd.DataFrame,
    model_out: str | Path,
    artifacts_out: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
    timestamp_col: str = DEFAULT_TIME_COL,
) -> dict:
    """Train GNN-Transformer on the strict chronological split."""
    return train_model_chronological(
        modeling_df=modeling_df,
        model_family="gnn_transformer",
        model_out=model_out,
        artifacts_out=artifacts_out,
        target_col=target_col,
        timestamp_col=timestamp_col,
    )


def train_model_chronological(
    modeling_df: pd.DataFrame,
    model_family: str,
    model_out: str | Path,
    artifacts_out: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
    timestamp_col: str = DEFAULT_TIME_COL,
    max_iter: int = 500,
    patience: int = 15,
    loss_type: str = "mse",
    alpha: float = 1.0,
    trial_num: int | None = None,
) -> dict:
    """Train one model family on strict fixed train/validation/test date windows."""
    if loss_type not in ("mse", "weighted_mse", "huber"):
        raise ValueError(f"loss_type must be one of mse/weighted_mse/huber, got {loss_type!r}")

    required_predictors = list(ACTIVE_PREDICTORS)
    missing_predictors = [c for c in required_predictors if c not in modeling_df.columns]
    if missing_predictors:
        raise ValueError(
            "Modeling dataframe is missing required ACTIVE_PREDICTORS columns: "
            f"{missing_predictors}"
        )

    # Hard-filter to the exact schema used by both model families.
    modeling_df = modeling_df[[timestamp_col, target_col, *required_predictors]].copy()

    split = split_chronological_months(
        modeling_df=modeling_df,
        timestamp_col=timestamp_col,
    )

    train_df = split["train"]
    val_df = split["validation"]
    test_df = split["test"]

    x_train, y_train = _prepare_xy_from_active(train_df, target_col=target_col)
    feature_columns = list(x_train.columns)

    x_val, y_val = _prepare_xy_for_features(val_df, feature_columns, target_col)
    x_test, y_test = _prepare_xy_for_features(test_df, feature_columns, target_col)

    model = build_model(model_family)

    loss_fn: WeightedMSELoss | None = None
    if loss_type == "weighted_mse":
        loss_fn = WeightedMSELoss(alpha=alpha, train_mean=float(y_train.mean()))
    elif loss_type == "huber":
        # absolute_error is the equivalent robust loss when HGBR has no huber option
        regressor = model.named_steps.get("regressor")
        if isinstance(regressor, HistGradientBoostingRegressor):
            regressor.set_params(loss=_HGBR_HUBER_LOSS)

    best_model, checkpoint_meta = _fit_with_checkpointing(
        model, x_train, y_train, x_val, y_val,
        max_iter=max_iter, patience=patience, loss_fn=loss_fn,
    )

    val_metrics = _regression_metrics(y_val, best_model.predict(x_val))
    test_metrics = _regression_metrics(y_test, best_model.predict(x_test))

    model_path = Path(model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)

    artifacts = {
        "model_family": model_family,
        "trial_num": trial_num,
        "target_column": target_col,
        "timestamp_column": timestamp_col,
        "feature_schema": required_predictors,
        "feature_columns": feature_columns,
        "num_features": len(feature_columns),
        "row_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "date_windows": split["windows"],
        "loss_type": loss_type,
        "max_iter": max_iter,
        "patience": patience,
        "best_iteration": checkpoint_meta["best_iteration"],
        "epochs_completed": checkpoint_meta["epochs_completed"],
        "training": checkpoint_meta,
        "metrics": {
            "validation": val_metrics,
            "test": test_metrics,
        },
        "model_path": str(model_path),
    }

    artifacts_path = Path(artifacts_out)
    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_path.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")

    # Append this run to the shared trials log for cross-trial comparison
    _append_trial_log(artifacts_path.parent.parent, artifacts)

    # Auto-generate loss curve plot
    _plot_loss_curve(checkpoint_meta, model_family, artifacts_path.parent)

    return artifacts


def _plot_loss_curve(checkpoint_meta: dict, model_family: str, outputs_dir: Path) -> None:
    """Save a train vs val RMSE per-iteration plot to outputs_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_h = checkpoint_meta.get("train_loss_history", [])
    val_h   = checkpoint_meta.get("val_loss_history", [])
    best_i  = checkpoint_meta.get("best_iteration", None)
    if not train_h:
        return

    iters = list(range(1, len(train_h) + 1))
    _BG, _SURF, _TEXT, _MUTED = "#0d1117", "#161b22", "#e6edf3", "#8b949e"
    _P = {
        "figure.facecolor": _BG, "axes.facecolor": _SURF,
        "axes.edgecolor": _MUTED, "axes.labelcolor": _TEXT,
        "xtick.color": _MUTED, "ytick.color": _MUTED,
        "text.color": _TEXT, "grid.color": "#21262d",
        "grid.linewidth": 0.6, "axes.grid": True,
        "font.family": "sans-serif", "font.size": 10, "figure.dpi": 150,
    }
    with plt.rc_context(_P):
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(iters, train_h, color="#7ecfb3", linewidth=1.4, label="Train RMSE")
        ax.plot(iters, val_h,   color="#4f8ef7", linewidth=1.4, label="Val RMSE")
        if best_i:
            ax.axvline(best_i, color="#f47067", linewidth=1.2, linestyle="--",
                       label=f"Best iter {best_i}  (val={val_h[best_i-1]:.4f})")
        ax.set_title(f"{model_family} — Train vs Val RMSE per Iteration",
                     fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Iteration", fontsize=12, fontweight="bold")
        ax.set_ylabel("RMSE (ppb)", fontsize=12, fontweight="bold")
        ax.tick_params(labelsize=10)
        ax.legend(fontsize=11, framealpha=0.9)
        plt.tight_layout()
        out_path = outputs_dir / "loss_vs_iteration.png"
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    print(f"Loss curve:    {out_path}")


def _append_trial_log(outputs_root: Path, artifacts: dict) -> None:
    """Append a summary row to outputs/trials_log.json for cross-trial comparison."""
    log_path = outputs_root / _TRIALS_LOG_NAME
    trials: list[dict] = []
    if log_path.exists():
        try:
            trials = json.loads(log_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            trials = []
    entry = {
        "trial_num": artifacts.get("trial_num"),
        "model_family": artifacts["model_family"],
        "num_features": artifacts["num_features"],
        "feature_columns": artifacts["feature_columns"],
        "best_iteration": artifacts["training"]["best_iteration"],
        "stopped_early": artifacts["training"]["stopped_early"],
        "max_iter": artifacts.get("max_iter"),
        "patience": artifacts.get("patience"),
        "loss_type": artifacts.get("loss_type"),
        "val_rmse": artifacts["metrics"]["validation"]["rmse"],
        "val_mae": artifacts["metrics"]["validation"]["mae"],
        "val_r2": artifacts["metrics"]["validation"]["r2"],
        "test_rmse": artifacts["metrics"]["test"]["rmse"],
        "test_mae": artifacts["metrics"]["test"]["mae"],
        "test_r2": artifacts["metrics"]["test"]["r2"],
    }
    trials.append(entry)
    log_path.write_text(json.dumps(trials, indent=2), encoding="utf-8")


def train_baseline_from_csv(
    dataset_csv: str | Path,
    model_out: str | Path,
    artifacts_out: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
    timestamp_col: str = DEFAULT_TIME_COL,
) -> dict:
    """Backward-compatible entry point — delegates to GNN-Transformer."""
    return train_gnn_transformer_from_csv(
        dataset_csv=dataset_csv,
        model_out=model_out,
        artifacts_out=artifacts_out,
        target_col=target_col,
        timestamp_col=timestamp_col,
    )


def train_gnn_transformer_from_csv(
    dataset_csv: str | Path,
    model_out: str | Path,
    artifacts_out: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
    timestamp_col: str = DEFAULT_TIME_COL,
) -> dict:
    """Load modeling dataframe from CSV and train GNN-Transformer."""
    return train_model_from_csv(
        dataset_csv=dataset_csv,
        model_family="gnn_transformer",
        model_out=model_out,
        artifacts_out=artifacts_out,
        target_col=target_col,
        timestamp_col=timestamp_col,
    )


def train_model_from_csv(
    dataset_csv: str | Path,
    model_family: str,
    model_out: str | Path,
    artifacts_out: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
    timestamp_col: str = DEFAULT_TIME_COL,
    max_iter: int = 500,
    patience: int = 15,
    loss_type: str = "mse",
    alpha: float = 1.0,
    trial_num: int | None = None,
) -> dict:
    """Load modeling dataframe from CSV, engineer features, and train."""
    modeling_df = pd.read_csv(dataset_csv, low_memory=False)
    modeling_df = engineer_cyclical_features(modeling_df)

    required_predictors = list(ACTIVE_PREDICTORS)
    missing_predictors = [c for c in required_predictors if c not in modeling_df.columns]
    if missing_predictors:
        raise ValueError(
            "Dataset CSV is missing required ACTIVE_PREDICTORS columns: "
            f"{missing_predictors}"
        )

    # Pre-filter ingestion to timestamp + target + exact feature schema.
    modeling_df = modeling_df[[timestamp_col, target_col, *required_predictors]].copy()

    return train_model_chronological(
        modeling_df=modeling_df,
        model_family=model_family,
        model_out=model_out,
        artifacts_out=artifacts_out,
        target_col=target_col,
        timestamp_col=timestamp_col,
        max_iter=max_iter,
        patience=patience,
        loss_type=loss_type,
        alpha=alpha,
        trial_num=trial_num,
    )


def _fit_with_checkpointing(
    pipeline: SKPipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    max_iter: int = 500,
    patience: int = 15,
    loss_fn: "WeightedMSELoss | None" = None,
) -> tuple[SKPipeline, dict]:
    """Fit pipeline with warm-start loop and early stopping on validation RMSE.

    Preprocessor steps are fitted once on training data only. The best-checkpoint
    regressor (lowest val RMSE) is saved back into the returned pipeline.
    """
    preprocessor = SKPipeline(pipeline.steps[:-1])
    regressor_name, regressor = pipeline.steps[-1]

    # Fit preprocessors on train only; transform all splits (no leakage)
    x_train_t = preprocessor.fit_transform(x_train, y_train)
    x_val_t = preprocessor.transform(x_val)

    is_hgbr = isinstance(regressor, HistGradientBoostingRegressor)
    # Pre-compute sample weights for HGBR (constant across iterations)
    hgbr_sw = loss_fn.sample_weights(y_train) if (is_hgbr and loss_fn is not None) else None

    if is_hgbr:
        regressor.set_params(warm_start=True, early_stopping=False)
    else:
        # MLPRegressor: max_iter=1 runs exactly one more iteration per call
        regressor.set_params(warm_start=True, max_iter=1)

    best_val_rmse = float("inf")
    best_regressor = None
    best_iter = 0
    no_improve = 0
    stopped_early = False
    train_loss_history: list[float] = []
    val_loss_history: list[float] = []

    print(f"  {'Iter':>5}  {'Train RMSE':>10}  {'Val RMSE':>10}  {'Best':>5}  {'No-Improve':>10}")
    print(f"  {'-----':>5}  {'----------':>10}  {'--------':>10}  {'-----':>5}  {'----------':>10}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(1, max_iter + 1):
            if is_hgbr:
                regressor.set_params(max_iter=i)
                regressor.fit(x_train_t, y_train, sample_weight=hgbr_sw)
            else:
                regressor.fit(x_train_t, y_train)

            y_train_pred = regressor.predict(x_train_t)
            y_val_pred   = regressor.predict(x_val_t)
            if loss_fn is not None:
                train_rmse = loss_fn.weighted_rmse(y_train, y_train_pred)
                val_rmse   = loss_fn.weighted_rmse(y_val, y_val_pred)
            else:
                train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
                val_rmse   = float(np.sqrt(mean_squared_error(y_val, y_val_pred)))
            train_loss_history.append(train_rmse)
            val_loss_history.append(val_rmse)

            improved = val_rmse < best_val_rmse
            if improved:
                best_val_rmse = val_rmse
                best_regressor = copy.deepcopy(regressor)
                best_iter = i
                no_improve = 0
            else:
                no_improve += 1

            marker = " ★" if improved else ""
            print(f"  {i:>5}  {train_rmse:>10.4f}  {val_rmse:>10.4f}  {best_iter:>5}  {no_improve:>10}{marker}", flush=True)

            if no_improve >= patience:
                stopped_early = True
                break

    print(f"  → Best iteration: {best_iter}  Val RMSE: {best_val_rmse:.4f}  Early stop: {stopped_early}")
    print()

    if best_regressor is None:
        raise RuntimeError("Training loop finished without producing a best checkpoint.")

    best_pipeline = SKPipeline(preprocessor.steps + [(regressor_name, best_regressor)])
    checkpoint_meta = {
        "best_iteration": best_iter,
        "epochs_completed": len(train_loss_history),
        "stopped_early": stopped_early,
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
    }
    return best_pipeline, checkpoint_meta


def _prepare_xy_from_active(
    df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Restrict features to the exact ordered ACTIVE_PREDICTORS schema."""
    missing_predictors = [c for c in ACTIVE_PREDICTORS if c not in df.columns]
    if missing_predictors:
        raise ValueError(
            "Split dataframe is missing required ACTIVE_PREDICTORS columns: "
            f"{missing_predictors}"
        )
    return _prepare_xy_for_features(df, list(ACTIVE_PREDICTORS), target_col)


def _prepare_xy_for_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing from split dataframe.")

    x = df.reindex(columns=feature_columns).copy()
    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")

    y = pd.to_numeric(df[target_col], errors="coerce")
    valid = y.notna()

    x = x.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    if x.empty:
        raise ValueError("Split has no valid rows after target filtering.")
    return x, y


def _regression_metrics(y_true, y_pred) -> dict:
    r2_value = None
    if len(y_true) >= 2:
        r2_value = float(r2_score(y_true, y_pred))
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": r2_value,
    }
