#!/usr/bin/env python3
"""
Generates:
  outputs/1_data_sources_provenance.png  — 22-predictor data-source infographic
  outputs/<model>/2_training_loss_iterations.png
  outputs/<model>/2_actual_vs_predicted_timeseries_<split>.png
  outputs/<model>/2_scatter_actual_vs_pred.png
  outputs/<model>/2_residuals_over_time.png
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# ── dark theme ────────────────────────────────────────────────────────────────
BG    = "#0d1117"
SURF  = "#161b22"
TEXT  = "#e6edf3"
MUTED = "#8b949e"
RED   = "#f47067"
BLUE  = "#4f8ef7"

_P = {
    "figure.facecolor": BG, "axes.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "grid.color": "#21262d",
    "grid.linewidth": 0.6, "axes.grid": True,
    "font.family": "sans-serif", "font.size": 10,
    "figure.dpi": 150,
}

# ── 22-predictor data-source mapping ─────────────────────────────────────────
SOURCES = [
    {
        "provider": "NASA TEMPO",
        "dataset":  "TEMPO NO2 L3 V03",
        "features": ["tempo_no2", "tempo_local_max", "tempo_local_spatial_variance"],
        "color":    "#4f8ef7",
    },
    {
        "provider": "ECMWF ERA5",
        "dataset":  "ERA5 Hourly Reanalysis",
        "features": ["blh", "thermal_inversion_proxy", "u10", "v10", "t2m", "d2m", "sp", "tcc"],
        "color":    "#7ecfb3",
    },
    {
        "provider": "Astronomical / ERA5",
        "dataset":  "Solar geometry",
        "features": ["solar_zenith_angle"],
        "color":    "#c678dd",
    },
    {
        "provider": "US DOT / OpenStreetMap",
        "dataset":  "AADT & Road Network",
        "features": ["traffic_proximity_index", "distance_to_major_road_km"],
        "color":    "#f47067",
    },
    {
        "provider": "USGS / NOAA",
        "dataset":  "Digital Elevation + Coastline",
        "features": ["elev", "distance_to_coast_km"],
        "color":    "#6e7ac7",
    },
    {
        "provider": "ESA WorldCover",
        "dataset":  "WorldCover 2020/2021",
        "features": ["wc_built"],
        "color":    "#e8a838",
    },
    {
        "provider": "US Census / GHS",
        "dataset":  "GHS Population Grid",
        "features": ["pop"],
        "color":    "#42b8a4",
    },
    {
        "provider": "Temporal / Cyclical",
        "dataset":  "Derived from timestamp",
        "features": ["hour_sin", "hour_cos", "day_of_week_sin", "is_weekend"],
        "color":    "#8b949e",
    },
]

TOTAL_FEATURES = sum(len(s["features"]) for s in SOURCES)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Data-source provenance infographic
# ─────────────────────────────────────────────────────────────────────────────

def _draw_card(ax, x0, y0, cw, ch, src):
    color = src["color"]

    # Card body
    ax.add_patch(mpatches.FancyBboxPatch(
        (x0, y0), cw, ch, boxstyle="round,pad=0.15",
        linewidth=0, facecolor=SURF, zorder=2,
    ))
    # Colored header band
    ax.add_patch(mpatches.FancyBboxPatch(
        (x0, y0), cw, 1.8, boxstyle="round,pad=0.15",
        linewidth=0, facecolor=color, alpha=0.88, zorder=3,
    ))
    # Left accent bar (body)
    ax.add_patch(mpatches.Rectangle(
        (x0, y0 + 1.8), 0.22, ch - 1.8, facecolor=color, alpha=0.35, zorder=3,
    ))
    # Provider name
    ax.text(x0 + cw / 2, y0 + 0.9, src["provider"],
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="white", zorder=4)
    # Feature count badge (top-right corner of header)
    ax.add_patch(mpatches.Circle(
        (x0 + cw - 0.6, y0 + 0.9), 0.55,
        facecolor="#0d1117", edgecolor="white", linewidth=0.7, zorder=4,
    ))
    ax.text(x0 + cw - 0.6, y0 + 0.9, str(len(src["features"])),
            ha="center", va="center", fontsize=9, fontweight="bold",
            color="white", zorder=5)
    # Dataset sub-label
    ax.text(x0 + 0.5, y0 + 2.15, src["dataset"],
            ha="left", va="top", fontsize=7, color=MUTED, style="italic", zorder=4)
    # Feature pills
    for j, feat in enumerate(src["features"]):
        fy = y0 + 2.85 + j * 0.90
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0 + 0.4, fy - 0.28), cw - 0.8, 0.62,
            boxstyle="round,pad=0.06",
            linewidth=0.7, edgecolor=color, facecolor="#0d1117", alpha=0.9, zorder=4,
        ))
        ax.text(x0 + cw / 2, fy + 0.04, feat,
                ha="center", va="center", fontsize=7.5,
                fontfamily="monospace", color=TEXT, zorder=5)


def generate_provenance_diagram():
    out_path = ROOT / "outputs" / "1_data_sources_provenance.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    N_COLS = 4
    CARD_W, CARD_H = 9.0, 11.5
    GAP_X, GAP_Y   = 0.8, 1.5
    X_OFF, Y_OFF    = 1.0, 3.5

    fig_w = N_COLS * CARD_W + (N_COLS - 1) * GAP_X + 2 * X_OFF
    fig_h = 2 * CARD_H + GAP_Y + Y_OFF + 2.5

    fig, ax = plt.subplots(figsize=(fig_w / 5, fig_h / 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.invert_yaxis()
    ax.axis("off")

    # Title
    ax.text(fig_w / 2, 1.5,
            f"TEMPO-AirNow NO₂  ·  Predictor Data Sources & Provenance  ·  {TOTAL_FEATURES} Features",
            ha="center", va="center", fontsize=13, fontweight="bold", color=TEXT, zorder=6)

    for i, src in enumerate(SOURCES):
        row, col = divmod(i, N_COLS)
        x0 = X_OFF + col * (CARD_W + GAP_X)
        y0 = Y_OFF + row * (CARD_H + GAP_Y)
        _draw_card(ax, x0, y0, CARD_W, CARD_H, src)

    ax.text(fig_w / 2, fig_h - 0.8,
            f"{len(SOURCES)} data sources  ·  {TOTAL_FEATURES} predictors  ·  "
            "GNN-Transformer & GNN-Mamba",
            ha="center", va="center", fontsize=8.5, color=MUTED)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Helpers for 2_* evaluation plots
# ─────────────────────────────────────────────────────────────────────────────

def _reindex_hourly(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col])
    grid = pd.date_range(
        df[ts_col].min().floor("h"), df[ts_col].max().ceil("h"),
        freq="1h", tz="UTC",
    )
    hourly = (
        df.set_index(ts_col)[["y_true", "y_pred"]]
        .resample("1h").mean()
        .reindex(grid)
    )
    hourly.index.name = ts_col
    return hourly.reset_index()


def _loss_history_from_model(model_path: Path) -> tuple[list, list]:
    """Extract per-iteration loss from fitted sklearn model attributes."""
    import joblib
    try:
        sys.path.insert(0, str(ROOT / "src"))
        os.environ.setdefault("PYTHONPATH", str(ROOT / "src"))
        model = joblib.load(model_path)
        reg = model.named_steps.get("regressor")
        if reg is None:
            return [], []
        # MLPRegressor
        if hasattr(reg, "loss_curve_") and reg.loss_curve_:
            train = [float(v) for v in reg.loss_curve_]
            return train, []
        # HistGradientBoostingRegressor
        if hasattr(reg, "train_score_") and reg.train_score_ is not None:
            train = [-float(v) for v in reg.train_score_]
            val   = [-float(v) for v in reg.validation_score_] if reg.validation_score_ is not None else []
            return train, val
    except Exception as exc:
        print(f"  [warn] Could not extract loss from model: {exc}")
    return [], []


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Per-model 2_* plots
# ─────────────────────────────────────────────────────────────────────────────

def generate_2_plots(model_family: str) -> list[Path]:
    model_dir   = ROOT / "outputs" / model_family
    model_path  = ROOT / "models" / model_family / f"{model_family}.joblib"
    art_path    = model_dir / "training_artifacts.json"
    val_csv     = model_dir / "predictions_validation.csv"
    test_csv    = model_dir / "predictions_test.csv"
    generated   = []

    if not val_csv.exists() or not test_csv.exists():
        print(f"  [skip] {model_family}: predictions CSVs not found — run evaluate.py first")
        return generated

    label = model_family.replace("_", "-").title()

    # ── 2a. Training loss vs iterations ──────────────────────────────────────
    train_loss, val_loss = [], []
    if art_path.exists():
        arts = json.loads(art_path.read_text())
        training = arts.get("training", {})
        train_loss = training.get("train_loss_history", [])
        val_loss   = training.get("val_loss_history", [])

    if not train_loss and model_path.exists():
        train_loss, val_loss = _loss_history_from_model(model_path)

    if train_loss:
        iters = list(range(1, len(train_loss) + 1))
        best_iter = None
        stopped_early = False
        if art_path.exists():
            t = json.loads(art_path.read_text()).get("training", {})
            best_iter     = t.get("best_iteration")
            stopped_early = t.get("stopped_early", False)

        out = model_dir / "2_training_loss_iterations.png"
        with plt.rc_context(_P):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(iters, train_loss, color=BLUE, linewidth=1.5, label="Train loss")
            if val_loss:
                ax.plot(iters[:len(val_loss)], val_loss, color=RED,
                        linewidth=1.5, linestyle="--", label="Val loss")
            if best_iter:
                ax.axvline(best_iter, color="#7ecfb3", linewidth=1.2, linestyle=":",
                           label=f"Best checkpoint (iter {best_iter})")
            title_suffix = f"  [early stop @ iter {len(train_loss)}]" if stopped_early else ""
            ax.set_title(f"{label} — Training Loss vs Iterations{title_suffix}", fontsize=11)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Loss")
            ax.legend(fontsize=9)
            plt.tight_layout()
            fig.savefig(out, dpi=300, bbox_inches="tight")
            plt.close(fig)
        print(f"Saved: {out}")
        generated.append(out)
    else:
        print(f"  [skip] {model_family}: no training loss history found")

    # ── 2b. Timeseries (val + test) ───────────────────────────────────────────
    for split_name, csv_path in [("validation", val_csv), ("test", test_csv)]:
        hourly = _reindex_hourly(pd.read_csv(csv_path))
        ts = hourly["timestamp"]
        out = model_dir / f"2_actual_vs_predicted_timeseries_{split_name}.png"
        split_label = "Validation (2024-06)" if split_name == "validation" else "Test (2024-07 to 09)"
        with plt.rc_context(_P):
            fig, ax = plt.subplots(figsize=(14, 4))
            ax.plot(ts, hourly["y_true"], color=MUTED, linewidth=0.7, label="Actual", alpha=0.9)
            ax.plot(ts, hourly["y_pred"], color=BLUE,  linewidth=0.7, label="Predicted", alpha=0.9)
            ax.set_title(f"{label} — Network Mean NO₂ ({split_label})", fontsize=10)
            ax.set_ylabel("Mean NO₂ (ppb)")
            ax.set_xlabel("Date (UTC)")
            ax.legend(fontsize=8, loc="upper right")
            plt.tight_layout()
            fig.savefig(out, dpi=300, bbox_inches="tight")
            plt.close(fig)
        print(f"Saved: {out}")
        generated.append(out)

    # ── 2c. Scatter actual vs predicted ──────────────────────────────────────
    out = model_dir / "2_scatter_actual_vs_pred.png"
    splits = [("Validation (2024-06)", pd.read_csv(val_csv)),
              ("Test (2024-07 to 09)", pd.read_csv(test_csv))]
    with plt.rc_context(_P):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"{label} — Actual vs Predicted NO₂ (ppb)", fontsize=12, color=TEXT)
        for ax, (slabel, df) in zip(axes, splits):
            lim = max(df["y_true"].max(), df["y_pred"].max()) * 1.05
            ax.scatter(df["y_true"], df["y_pred"], s=1.5, alpha=0.15,
                       color=BLUE, rasterized=True)
            ax.plot([0, lim], [0, lim], color=RED, linewidth=1, linestyle="--")
            denom = ((df["y_true"] - df["y_true"].mean()) ** 2).sum()
            r2  = 1 - ((df["y_pred"] - df["y_true"]) ** 2).sum() / max(denom, 1e-10)
            mae = (df["y_pred"] - df["y_true"]).abs().mean()
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            ax.set_xlabel("Actual NO₂ (ppb)"); ax.set_ylabel("Predicted NO₂ (ppb)")
            ax.set_title(f"{slabel}\nMAE={mae:.2f} ppb  R²={r2:.3f}", fontsize=9)
        plt.tight_layout()
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {out}")
    generated.append(out)

    # ── 2d. Residuals over time ───────────────────────────────────────────────
    out = model_dir / "2_residuals_over_time.png"
    splits_res = [("Validation (2024-06)", val_csv), ("Test (2024-07 to 09)", test_csv)]
    with plt.rc_context(_P):
        fig, axes = plt.subplots(1, 2, figsize=(16, 4))
        fig.suptitle(f"{label} — Residuals Over Time (Predicted − Actual, ppb)",
                     fontsize=11, color=TEXT)
        for ax, (slabel, csv_path) in zip(axes, splits_res):
            hourly = _reindex_hourly(pd.read_csv(csv_path))
            hourly["residual"] = hourly["y_pred"] - hourly["y_true"]
            ts = hourly["timestamp"]
            ax.plot(ts, hourly["residual"], color=BLUE, linewidth=0.7, alpha=0.85)
            ax.axhline(0, color=RED, linewidth=1, linestyle="--")
            ax.fill_between(ts, hourly["residual"], 0,
                            where=(hourly["residual"] > 0), color=RED,   alpha=0.12)
            ax.fill_between(ts, hourly["residual"], 0,
                            where=(hourly["residual"] < 0), color=BLUE,  alpha=0.12)
            bias = hourly["residual"].mean()
            ax.text(0.02, 0.97, f"mean bias = {bias:.3f} ppb",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8, color=TEXT)
            ax.set_title(slabel, fontsize=9)
            ax.set_ylabel("Residual (ppb)")
            ax.set_xlabel("Date (UTC)")
        plt.tight_layout()
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: {out}")
    generated.append(out)

    return generated


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("── Generating 1_data_sources_provenance.png ──")
    generate_provenance_diagram()

    for family in ("gnn_transformer", "gnn_mamba"):
        print(f"\n── Generating 2_* plots for {family} ──")
        generate_2_plots(family)

    print("\nDone.")


if __name__ == "__main__":
    main()
