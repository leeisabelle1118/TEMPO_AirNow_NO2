#!/usr/bin/env python3
"""Visualization script — GNN-Transformer and GNN-Mamba comparison."""

from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT      = Path(__file__).resolve().parents[1]
PLOTS_DIR = ROOT / "outputs/plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "GNN-Transformer": ROOT / "outputs/gnn_transformer",
    "GNN-Mamba":       ROOT / "outputs/gnn_mamba",
}
MODEL_COLORS = {
    "GNN-Transformer": "#4f8ef7",
    "GNN-Mamba":       "#7ecfb3",
}

BLUE  = "#4f8ef7"
GREEN = "#7ecfb3"
RED   = "#f47067"
GREY  = "#8b949e"
BG    = "#0d1117"
SURF  = "#161b22"
TEXT  = "#e6edf3"
MUTED = "#8b949e"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "grid.color": "#21262d",
    "grid.linewidth": 0.6, "axes.grid": True,
    "font.family": "sans-serif", "font.size": 10,
    "figure.dpi": 150,
})


def _load(model_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    val = pd.read_csv(model_dir / "predictions_validation.csv")
    tst = pd.read_csv(model_dir / "predictions_test.csv")
    for df in (val, tst):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["residual"]  = df["y_pred"] - df["y_true"]
    return val, tst


def scatter_plots() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Predicted vs Actual NO2 (ppb)", fontsize=14, color=TEXT)
    for row, (name, model_dir) in enumerate(MODELS.items()):
        val, tst = _load(model_dir)
        color = MODEL_COLORS[name]
        for col, (df, split_label) in enumerate([(val, "Validation (2024-06)"), (tst, "Test (2024-07 to 09)")]):
            ax = axes[row][col]
            lim = max(df["y_true"].max(), df["y_pred"].max()) * 1.05
            ax.scatter(df["y_true"], df["y_pred"], s=1.5, alpha=0.15, color=color, rasterized=True)
            ax.plot([0, lim], [0, lim], color=RED, linewidth=1, linestyle="--", label="1:1")
            r2  = 1 - ((df["y_pred"] - df["y_true"])**2).sum() / ((df["y_true"] - df["y_true"].mean())**2).sum()
            mae = (df["y_pred"] - df["y_true"]).abs().mean()
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            ax.set_xlabel("Actual NO2 (ppb)"); ax.set_ylabel("Predicted NO2 (ppb)")
            ax.set_title(f"{name} - {split_label}\nMAE={mae:.2f} ppb  R2={r2:.3f}", fontsize=9)
            ax.legend(fontsize=7)
    plt.tight_layout(); _save("scatter_predicted_vs_actual.png")


def timeseries_plots() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharey="row")
    fig.suptitle("Actual vs Predicted NO2 - Hourly Network Mean (ppb)", fontsize=14, color=TEXT)
    for row, (name, model_dir) in enumerate(MODELS.items()):
        val, tst = _load(model_dir)
        color = MODEL_COLORS[name]
        for col, (df, split_label) in enumerate([(val, "Validation (2024-06)"), (tst, "Test (2024-07 to 09)")]):
            ax = axes[row][col]
            hourly = df.set_index("timestamp").resample("1h").mean(numeric_only=True)
            ax.plot(hourly.index, hourly["y_true"], color=GREY, linewidth=0.7, label="Actual", alpha=0.9)
            ax.plot(hourly.index, hourly["y_pred"], color=color, linewidth=0.7, label="Predicted", alpha=0.9)
            ax.set_title(f"{name} - {split_label}", fontsize=9)
            ax.set_ylabel("Mean NO2 (ppb)"); ax.legend(fontsize=7, loc="upper right")
            if row == 1: ax.set_xlabel("Date (UTC)")
    plt.tight_layout(); _save("timeseries_actual_vs_predicted.png")


def residual_histograms() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Residual Distribution - Predicted minus Actual (ppb)", fontsize=14, color=TEXT)
    for row, (name, model_dir) in enumerate(MODELS.items()):
        val, tst = _load(model_dir)
        color = MODEL_COLORS[name]
        for col, (df, split_label) in enumerate([(val, "Validation"), (tst, "Test")]):
            ax = axes[row][col]
            ax.hist(df["residual"].clip(-20, 20), bins=80, color=color, alpha=0.8, edgecolor="none")
            ax.axvline(0, color=RED, linewidth=1, linestyle="--")
            ax.axvline(df["residual"].mean(), color="white", linewidth=1, linestyle=":",
                       label=f"mean={df['residual'].mean():.2f}")
            ax.set_xlabel("Residual (ppb)"); ax.set_ylabel("Count")
            ax.set_title(f"{name} - {split_label}", fontsize=9); ax.legend(fontsize=7)
    plt.tight_layout(); _save("residual_distribution.png")


def residuals_over_time_plots() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharey="row")
    fig.suptitle("Mean Residual Over Time (ppb)", fontsize=14, color=TEXT)
    for row, (name, model_dir) in enumerate(MODELS.items()):
        val, tst = _load(model_dir)
        color = MODEL_COLORS[name]
        for col, (df, split_label) in enumerate([(val, "Validation (2024-06)"), (tst, "Test (2024-07 to 09)")]):
            ax = axes[row][col]
            hr = df.set_index("timestamp")["residual"].resample("1h").mean()
            ax.plot(hr.index, hr.values, color=color, linewidth=0.6, alpha=0.85)
            ax.axhline(0, color=RED, linewidth=1, linestyle="--")
            ax.fill_between(hr.index, hr.values, 0, where=(hr.values > 0), color=RED, alpha=0.15)
            ax.fill_between(hr.index, hr.values, 0, where=(hr.values < 0), color=BLUE, alpha=0.15)
            ax.set_title(f"{name} - {split_label}", fontsize=9); ax.set_ylabel("Mean residual (ppb)")
            if row == 1: ax.set_xlabel("Date (UTC)")
    plt.tight_layout(); _save("residuals_over_time.png")


def per_station_summary() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Per-Station Test Metrics", fontsize=14, color=TEXT)
    for col, (name, model_dir) in enumerate(MODELS.items()):
        _, tst = _load(model_dir)
        color = MODEL_COLORS[name]
        station = (
            tst.groupby(["latitude", "longitude"], group_keys=False)
            .apply(lambda g: pd.Series({
                "mae":  (g["y_pred"] - g["y_true"]).abs().mean(),
                "bias": (g["y_pred"] - g["y_true"]).mean(),
            }), include_groups=False)
            .reset_index().sort_values("mae", ascending=False)
        )
        top = station.head(40)
        ax = axes[0][col]
        ax.barh(range(len(top)), top["mae"].values, color=color, alpha=0.85)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([f"{r.latitude:.1f},{r.longitude:.1f}" for _, r in top.iterrows()], fontsize=6)
        ax.invert_yaxis(); ax.set_xlabel("MAE (ppb)")
        ax.set_title(f"{name} - Top 40 stations by MAE", fontsize=9)
        ax = axes[1][col]
        ax.hist(station["bias"], bins=40, color=color, alpha=0.85, edgecolor="none")
        ax.axvline(0, color=RED, linewidth=1, linestyle="--")
        ax.set_xlabel("Mean bias per station (ppb)"); ax.set_ylabel("Station count")
        ax.set_title(f"{name} - Bias distribution (all stations)", fontsize=9)
    plt.tight_layout(); _save("per_station_summary.png")


def model_comparison_plot() -> None:
    metric_keys = [("mae", "MAE (ppb)"), ("rmse", "RMSE (ppb)"), ("r2", "R2")]
    splits = ["validation", "test"]
    width = 0.18

    fig, axes = plt.subplots(1, len(metric_keys), figsize=(14, 5))
    fig.suptitle("GNN-Transformer vs GNN-Mamba - All Metrics", fontsize=14, color=TEXT)
    for ax_idx, (mk, ylabel) in enumerate(metric_keys):
        ax = axes[ax_idx]
        for s_idx, split in enumerate(splits):
            for m_idx, (name, model_dir) in enumerate(MODELS.items()):
                a = json.loads((model_dir / "training_artifacts.json").read_text())
                v = a["metrics"][split][mk]
                offset = (s_idx * len(MODELS) + m_idx - 1.5) * width
                color = MODEL_COLORS[name]
                bar = ax.bar(offset, v, width=width, color=color, alpha=0.9 if split == "test" else 0.55,
                             label=f"{name} ({split})" if ax_idx == 0 else "")
                ax.text(bar[0].get_x() + bar[0].get_width() / 2, bar[0].get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_ylabel(ylabel); ax.set_title(ylabel, fontsize=10)
        ax.set_xticks([]); ax.set_xlim(-0.45, 0.45)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               framealpha=0.3, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(); _save("model_comparison.png")


def training_loss_plot() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Loss vs Iteration", fontsize=14, color=TEXT)

    transformer = _load_pipeline("gnn_transformer")
    transformer_reg = transformer.named_steps["regressor"]
    transformer_loss = np.asarray(transformer_reg.loss_curve_, dtype=float)
    transformer_iter = np.arange(1, len(transformer_loss) + 1)

    ax = axes[0]
    ax.plot(transformer_iter, transformer_loss, color=BLUE, linewidth=1.6)
    ax.set_title("GNN-Transformer", fontsize=10)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.text(
        0.02,
        0.98,
        f"final loss = {transformer_loss[-1]:.3f}\niterations = {transformer_reg.n_iter_}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        color=TEXT,
        bbox={"facecolor": SURF, "edgecolor": MUTED, "alpha": 0.7},
    )

    mamba = _load_pipeline("gnn_mamba")
    mamba_reg = mamba.named_steps["regressor"]
    train_loss = -np.asarray(mamba_reg.train_score_, dtype=float)
    val_loss = -np.asarray(mamba_reg.validation_score_, dtype=float)
    mamba_iter = np.arange(1, len(train_loss) + 1)

    ax = axes[1]
    ax.plot(mamba_iter, train_loss, color=GREEN, linewidth=1.6, label="Train loss")
    ax.plot(mamba_iter, val_loss, color=RED, linewidth=1.4, linestyle="--", label="Validation loss")
    ax.set_title("GNN-Mamba", fontsize=10)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.text(
        0.02,
        0.98,
        f"final train loss = {train_loss[-1]:.3f}\nfinal val loss = {val_loss[-1]:.3f}\niterations = {mamba_reg.n_iter_}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        color=TEXT,
        bbox={"facecolor": SURF, "edgecolor": MUTED, "alpha": 0.7},
    )

    plt.tight_layout(); _save("training_loss_vs_iteration.png")


def _save(filename: str) -> None:
    out = PLOTS_DIR / filename
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def _load_pipeline(model_family: str):
    import joblib

    model_path = ROOT / "models" / f"{model_family}.joblib"
    src_path = ROOT / "src"
    current = os.environ.get("PYTHONPATH", "")
    if str(src_path) not in current.split(os.pathsep):
        os.environ["PYTHONPATH"] = str(src_path) if not current else f"{src_path}{os.pathsep}{current}"
    return joblib.load(model_path)


def main() -> None:
    print("Generating plots for both models...")
    training_loss_plot()
    scatter_plots()
    timeseries_plots()
    residual_histograms()
    residuals_over_time_plots()
    per_station_summary()
    model_comparison_plot()
    print(f"\nAll plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
