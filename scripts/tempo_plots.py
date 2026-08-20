#!/usr/bin/env python3
"""
scripts/tempo_plots.py

Reusable plotting functions for TEMPO_AirNow_NO2, styled to match
TEMPO_Replication's graphs_for_paper/ conventions.

Each function takes plain pandas/numpy inputs so it can be called directly
from other scripts (data_loading.py / evaluate.py / notebooks) without
restructuring anything. Expected columns mirror the project's real schema:
    station_id, latitude, longitude, timestamp, y_true, y_pred, ...
(see outputs/<model_family>/predictions_test.csv and
outputs/runs/tier2_core15_1h/predictions.parquet)

Run this file directly to regenerate the full diagnostic set from the
project's actual trained-model outputs (gnn_mamba vs. gnn_transformer,
test-period predictions, real AirNow station locations):
    python3 scripts/tempo_plots.py
Figures land in outputs/figures/tempo_plots/.
"""

import json
import functools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from matplotlib.projections import PolarAxes
import mpl_toolkits.axisartist.floating_axes as FA
import mpl_toolkits.axisartist.grid_finder as GF

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader

ROOT = Path(__file__).resolve().parents[1]

# ---- shared style, close to graphs_for_paper look ------------------------
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "legend.fontsize": 10,
})

MODEL_COLORS = {"gnn_transformer": "#4C72B0", "gnn_mamba": "#DD8452", "obs": "#2b2b2b"}


# ---------------------------------------------------------------------
# 1. Density scatterplot: predicted vs actual, hexbin so it holds up
#    at full dataset size (hundreds of thousands of hourly obs)
# ---------------------------------------------------------------------
def density_scatter(y_true, y_pred, model_name="model", units="ppb", ax=None):
    """
    y_true, y_pred: 1D array-like, same length, real NO2 units.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]

    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    bias = np.mean(y_pred - y_true)

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 6))

    lims = [0, max(y_true.max(), y_pred.max()) * 1.05]
    hb = ax.hexbin(y_true, y_pred, gridsize=60, cmap="viridis",
                    bins="log", extent=[*lims, *lims], mincnt=1)
    ax.plot(lims, lims, color="crimson", lw=1.3, ls="--", label="1:1 line")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(f"Observed NO$_2$ ({units})")
    ax.set_ylabel(f"Predicted NO$_2$ ({units})")
    ax.set_title(f"{model_name}: predicted vs. observed")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.98, 0.03,
            f"R$^2$ = {r2:.3f}\nRMSE = {rmse:.2f} {units}\nBias = {bias:+.2f} {units}\nN = {len(y_true):,}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    if own_fig:
        fig.colorbar(hb, ax=ax, label="log$_{10}$(count)", shrink=0.8)
        fig.tight_layout()
        return fig
    return ax


# ---------------------------------------------------------------------
# 1b. Direct GNN-Transformer vs GNN-Mamba head-to-head comparison
# ---------------------------------------------------------------------
def model_comparison_scatter(y_true, pred_transformer, pred_mamba, units="ppb"):
    """
    Side-by-side density scatter, shared axis limits and color scale,
    so the two architectures are directly comparable at a glance.
    """
    y_true = np.asarray(y_true, dtype=float)
    pred_transformer = np.asarray(pred_transformer, dtype=float)
    pred_mamba = np.asarray(pred_mamba, dtype=float)

    lims = [0, max(y_true.max(), pred_transformer.max(), pred_mamba.max()) * 1.05]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    for ax, pred, name, color in zip(
        axes, [pred_transformer, pred_mamba],
        ["GNN-Transformer", "GNN-Mamba"],
        [MODEL_COLORS["gnn_transformer"], MODEL_COLORS["gnn_mamba"]],
    ):
        r2 = 1 - np.sum((y_true - pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
        rmse = np.sqrt(np.mean((y_true - pred) ** 2))
        hb = ax.hexbin(y_true, pred, gridsize=55, cmap="viridis", bins="log",
                        extent=[*lims, *lims], mincnt=1)
        ax.plot(lims, lims, color="crimson", lw=1.3, ls="--")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Observed NO$_2$ ({units})")
        ax.set_title(name, color=color)
        ax.text(0.98, 0.03, f"R$^2$ = {r2:.3f}\nRMSE = {rmse:.2f} {units}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round", fc="white", ec=color, alpha=0.9, lw=1.5))
    axes[0].set_ylabel(f"Predicted NO$_2$ ({units})")
    fig.suptitle("GNN-Transformer vs. GNN-Mamba: predicted vs. observed", fontweight="bold")
    fig.colorbar(hb, ax=axes, label="log$_{10}$(count)", shrink=0.75, pad=0.02)
    return fig


def model_comparison_metrics_bar(metrics, units="ppb"):
    """
    metrics: dict like
        {"gnn_transformer": {"R2": 0.648, "RMSE": 5.1, "MAE": 3.4},
         "gnn_mamba":       {"R2": 0.722, "RMSE": 4.3, "MAE": 2.9}}
    One subplot per metric, one bar per model -- clean head-to-head readout.
    """
    models = list(metrics.keys())
    metric_names = list(next(iter(metrics.values())).keys())
    fig, axes = plt.subplots(1, len(metric_names), figsize=(3.2 * len(metric_names), 4.5))
    if len(metric_names) == 1:
        axes = [axes]

    display_names = {"gnn_transformer": "GNN-Transformer", "gnn_mamba": "GNN-Mamba"}
    title_map = {"R2": "Test R$^2$", "val_R2": "Val R$^2$", "RMSE": "RMSE", "MAE": "MAE"}
    for ax, metric in zip(axes, metric_names):
        vals = [metrics[m][metric] for m in models]
        colors = [MODEL_COLORS.get(m, "0.5") for m in models]
        is_r2 = "R2" in metric
        bars = ax.bar([display_names.get(m, m) for m in models], vals, color=colors, alpha=0.9, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if is_r2 else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(title_map.get(metric, metric))
        ax.tick_params(axis="x", labelrotation=15)
        ax.set_ylabel("" if is_r2 else units)
    fig.suptitle("GNN-Transformer vs. GNN-Mamba: final metrics", fontweight="bold")
    fig.tight_layout()
    return fig


def model_comparison_metrics_bar_real():
    """Pulls the two models' actual test/val R2 straight from their
    evaluation_metrics.json (gnn_mamba: 15-predictor tier, gnn_transformer:
    27-predictor tier -- these are the real, currently-trained runs)."""
    metrics = {}
    for family in ("gnn_transformer", "gnn_mamba"):
        d = json.loads((ROOT / "outputs" / family / "evaluation_metrics.json").read_text())
        metrics[family] = {"R2": d["metrics"]["test"]["r2"], "val_R2": d["metrics"]["validation"]["r2"]}
    return model_comparison_metrics_bar(metrics, units="")


# ---------------------------------------------------------------------
# 1c. Real permutation feature importance (delta-RMSE when a feature is
#     shuffled) -- the project's actual importance diagnostic, wired in
#     directly from feature_importance.json for each model.
# ---------------------------------------------------------------------
def permutation_importance_bar(model_family, max_display=15):
    records = json.loads((ROOT / "outputs" / model_family / "feature_importance.json").read_text())
    records = sorted(records, key=lambda r: abs(r["importance_delta_rmse"]), reverse=True)[:max_display]
    names = [r["feature"] for r in records][::-1]
    vals = [r["importance_delta_rmse"] for r in records][::-1]

    display_names = {"gnn_transformer": "GNN-Transformer", "gnn_mamba": "GNN-Mamba"}
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(names) + 2))
    ax.barh(range(len(names)), vals, color=MODEL_COLORS.get(model_family, "0.5"))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Increase in test RMSE when feature is permuted (ppb)")
    ax.set_title(f"{display_names.get(model_family, model_family)}: permutation feature importance")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------
# 1d. Taylor diagram -- correlation, normalized std dev, and RMSE
#     all in one plot. The standard atmospheric-science way to compare
#     several models against one observed reference at a glance.
#     (self-contained port of the common mpl_toolkits floating_axes
#     recipe -- no extra dependency beyond matplotlib)
# ---------------------------------------------------------------------
class TaylorDiagram:
    """
    Plots model std dev (radius) and correlation with obs (angle) on a
    polar-style diagram. Distance from the "REF" point on the x-axis is
    proportional to centered RMSE. Add each model with add_sample().
    """
    def __init__(self, ref_std, fig=None, rect=111, label="Reference",
                 std_range=(0, 1.6), corr_ticks=None):
        self.ref_std = ref_std
        tr = PolarAxes.PolarTransform()

        if corr_ticks is None:
            corr_ticks = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                                    0.8, 0.9, 0.95, 0.99, 1.0])
        angles = np.arccos(corr_ticks)
        grid_loc1 = GF.FixedLocator(angles)
        tick_fmt1 = GF.DictFormatter(dict(zip(angles, [f"{c:.2f}" for c in corr_ticks])))

        smin, smax = std_range[0] * ref_std, std_range[1] * ref_std
        ghelper = FA.GridHelperCurveLinear(
            tr, extremes=(0, np.pi / 2, smin, smax),
            grid_locator1=grid_loc1, tick_formatter1=tick_fmt1)

        if fig is None:
            fig = plt.figure(figsize=(7.5, 7.5))
        ax = FA.FloatingSubplot(fig, rect, grid_helper=ghelper)
        fig.add_subplot(ax)

        ax.axis["top"].set_axis_direction("bottom")
        ax.axis["top"].toggle(ticklabels=True, label=True)
        ax.axis["top"].major_ticklabels.set_axis_direction("top")
        ax.axis["top"].label.set_axis_direction("top")
        ax.axis["top"].label.set_text("Correlation")
        ax.axis["top"].label.set_fontweight("bold")

        ax.axis["left"].set_axis_direction("bottom")
        ax.axis["left"].label.set_text("Standard deviation")
        ax.axis["left"].label.set_fontweight("bold")

        ax.axis["right"].set_axis_direction("top")
        ax.axis["right"].toggle(ticklabels=True)
        ax.axis["right"].major_ticklabels.set_axis_direction("left")

        ax.axis["bottom"].set_visible(False)

        self._ax = ax
        self.ax = ax.get_aux_axes(tr)
        self.fig = fig
        self.samplePoints = []
        self.smax = smax

        # reference point + arc at ref_std
        l, = self.ax.plot([0], ref_std, marker="*", color=MODEL_COLORS["obs"],
                           ms=16, ls="", label=label, zorder=5)
        t = np.linspace(0, np.pi / 2)
        self.ax.plot(t, np.full_like(t, ref_std), color="0.6", ls="--", lw=1)
        self.samplePoints.append(l)

    def add_sample(self, stddev, corrcoef, *args, **kwargs):
        pt, = self.ax.plot(np.arccos(corrcoef), stddev, *args, **kwargs)
        self.samplePoints.append(pt)
        return pt

    def add_rmse_contours(self, levels=5, **kwargs):
        rs, ts = np.meshgrid(np.linspace(0, self.smax, 100), np.linspace(0, np.pi / 2, 100))
        rms = np.sqrt(self.ref_std ** 2 + rs ** 2 - 2 * self.ref_std * rs * np.cos(ts))
        contours = self.ax.contour(ts, rs, rms, levels, colors="0.5", linewidths=0.7, linestyles="dotted")
        self.ax.clabel(contours, inline=True, fontsize=8, fmt="%.1f")
        return contours


def taylor_diagram(y_true, preds_dict, colors=None, markers=None, title=None):
    """
    y_true: 1D observed array
    preds_dict: {"GNN-Transformer": pred_array, "GNN-Mamba": pred_array, ...}
    Each model's std dev + correlation-with-obs is plotted as one point.
    Dotted contours show centered RMSE distance from the reference (star).
    """
    y_true = np.asarray(y_true, dtype=float)
    ref_std = np.std(y_true)

    default_colors = {"GNN-Transformer": MODEL_COLORS["gnn_transformer"],
                       "GNN-Mamba": MODEL_COLORS["gnn_mamba"]}
    colors = colors or default_colors
    markers = markers or {}

    fig = plt.figure(figsize=(7.5, 7.5))
    td = TaylorDiagram(ref_std, fig=fig, label="Observed (AirNow)")
    td.add_rmse_contours(levels=5)

    for name, pred in preds_dict.items():
        pred = np.asarray(pred, dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(pred)
        std = np.std(pred[mask])
        corr = np.corrcoef(y_true[mask], pred[mask])[0, 1]
        td.add_sample(std, corr, marker=markers.get(name, "o"),
                      ms=13, ls="", color=colors.get(name, None),
                      mec="0.2", mew=0.6, label=name, zorder=6)

    fig.legend(handles=td.samplePoints, labels=[l.get_label() for l in td.samplePoints],
               loc="upper right", bbox_to_anchor=(0.95, 0.88), frameon=False)
    fig.suptitle(title or "Taylor diagram: model skill vs. observed NO$_2$", fontweight="bold", y=1.02)
    return fig


# ---------------------------------------------------------------------
# 2. Continuous timeseries with residuals, reindexed to hourly so
#    missing TEMPO coverage shows as a visual gap, not interpolation
# ---------------------------------------------------------------------
def continuous_timeseries(df, station_id, time_col="timestamp",
                           true_col="y_true", pred_col="y_pred",
                           station_col="station_id", units="ppb", gap_hours=2,
                           smooth_window=6):
    """
    df: long-format frame with one row per station-hour.
    Sorts on the real timestamps (no reindex to a clock-aligned hourly grid --
    real per-model exports here carry sub-minute jitter, so an exact-hour
    reindex would silently drop nearly every point). Gaps in TEMPO passes /
    AirNow reporting longer than gap_hours get an explicit NaN break inserted
    so they render as a visual break rather than a straight line across.

    smooth_window: centered rolling-mean window (in hours) applied within each
    contiguous segment before plotting, purely to de-jag the line for
    readability -- computed separately per segment so it never smooths across
    a real coverage gap.
    """
    sub = df[df[station_col] == station_id].copy()
    sub[time_col] = pd.to_datetime(sub[time_col])
    sub = sub.sort_values(time_col).reset_index(drop=True)

    gaps = sub[time_col].diff() > pd.Timedelta(hours=gap_hours)
    segment = gaps.cumsum()
    if smooth_window and smooth_window > 1:
        for col in (true_col, pred_col):
            sub[col] = sub.groupby(segment)[col].transform(
                lambda s: s.rolling(smooth_window, center=True, min_periods=1).mean())
    sub["residual"] = sub[pred_col] - sub[true_col]

    if gaps.any():
        breaks = pd.DataFrame({
            time_col: sub.loc[gaps, time_col] - pd.Timedelta(minutes=1),
            true_col: np.nan, pred_col: np.nan, "residual": np.nan,
        })
        sub = pd.concat([sub, breaks]).sort_values(time_col).reset_index(drop=True)
    sub = sub.set_index(time_col)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(sub.index, sub[true_col], color="#0026ff", lw=1.1, label="Observed (AirNow)")
    ax1.plot(sub.index, sub[pred_col], color="#ff0000", lw=1.0, alpha=0.85, label="Predicted")
    ax1.set_ylabel(f"NO$_2$ ({units})")
    ax1.set_title(f"Station {station_id}: continuous hourly prediction vs. observation")
    ax1.legend(loc="upper right", frameon=False, ncol=2)

    ax2.axhline(0, color="0.4", lw=0.8)
    ax2.fill_between(sub.index, sub["residual"], 0,
                      where=sub["residual"] >= 0, color="crimson", alpha=0.5, step=None)
    ax2.fill_between(sub.index, sub["residual"], 0,
                      where=sub["residual"] < 0, color="steelblue", alpha=0.5, step=None)
    ax2.set_ylabel(f"Residual\n(pred - obs)")
    ax2.set_xlabel("Date")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------
# 3. Diurnal cycle evaluation: mean +/- IQR by hour-of-day, obs vs pred
# ---------------------------------------------------------------------
def diurnal_cycle(df, hour_col="hour", true_col="y_true", pred_col="y_pred",
                   model_name="model", units="ppb", start_hour=0, title=None):
    """Hours are shown in a 24h cycle starting at start_hour. Pass start_hour=11
    if true_col itself has a coverage gap (e.g. an unfiltered model-prediction
    export, which only has rows for hours where TEMPO delivered a co-located
    retrieval) so the missing stretch lands at the plot's edges instead of
    splitting it down the middle -- not needed when true_col comes from raw
    AirNow observations, which cover all 24 hours natively."""
    g = df.groupby(hour_col)
    hours = np.array([(start_hour + i) % 24 for i in range(24)])
    obs_med = g[true_col].median().reindex(hours)
    obs_q1, obs_q3 = g[true_col].quantile(.25).reindex(hours), g[true_col].quantile(.75).reindex(hours)
    pred_med = g[pred_col].median().reindex(hours)
    pred_q1, pred_q3 = g[pred_col].quantile(.25).reindex(hours), g[pred_col].quantile(.75).reindex(hours)

    x = np.arange(24)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.fill_between(x, obs_q1.to_numpy(), obs_q3.to_numpy(), color=MODEL_COLORS["obs"], alpha=0.15)
    ax.plot(x, obs_med.to_numpy(), color=MODEL_COLORS["obs"], lw=2, label="Observed (median, IQR)")
    ax.fill_between(x, pred_q1.to_numpy(), pred_q3.to_numpy(), color=MODEL_COLORS["gnn_mamba"], alpha=0.2)
    ax.plot(x, pred_med.to_numpy(), color=MODEL_COLORS["gnn_mamba"], lw=2, ls="--", label=f"{model_name} (median, IQR)")

    ax.set_xticks(x[::3])
    ax.set_xticklabels([f"{h:02d}" for h in hours[::3]])
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel(f"NO$_2$ ({units})")
    ax.set_title(title or "Diurnal cycle: rush-hour peaks and overnight minimum", fontsize=13)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------
# 4. Extreme-episode stress test: performance stratified by NO2 bin,
#    highlighting the >25-50 ppb underprediction you already found
# ---------------------------------------------------------------------
def extreme_episode_stress_test(y_true, y_pred, bins=(0, 10, 20, 30, 40, 60, np.inf),
                                 model_name="model", units="ppb"):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    labels = [f"{bins[i]:.0f}-{bins[i+1]:.0f}" if np.isfinite(bins[i+1]) else f"{bins[i]:.0f}+"
              for i in range(len(bins) - 1)]
    cats = pd.cut(y_true, bins=bins, labels=labels, right=False)
    d = pd.DataFrame({"bin": cats, "err": y_pred - y_true, "abs_err": np.abs(y_pred - y_true)})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = labels
    box_data = [d.loc[d["bin"] == b, "err"].dropna().values for b in order]
    bp = axes[0].boxplot(box_data, labels=order, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(MODEL_COLORS["gnn_mamba"]); patch.set_alpha(0.6)
    axes[0].axhline(0, color="crimson", ls="--", lw=1)
    axes[0].set_xlabel(f"Observed NO$_2$ bin ({units})")
    axes[0].set_ylabel(f"Prediction error, pred - obs ({units})")
    axes[0].set_title(f"{model_name}: error distribution by pollution level")

    counts = d.groupby("bin", observed=True)["abs_err"].agg(["mean", "count"]).reindex(order)
    axes[1].bar(order, counts["mean"], color=MODEL_COLORS["gnn_transformer"], alpha=0.85)
    for i, (m, n) in enumerate(zip(counts["mean"], counts["count"])):
        axes[1].text(i, m, f"n={int(n):,}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xlabel(f"Observed NO$_2$ bin ({units})")
    axes[1].set_ylabel(f"Mean absolute error ({units})")
    axes[1].set_title("Underprediction grows at high-NO$_2$ / inversion spikes")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------
# 5. Cartopy basemap helper -- real coastlines, state/province borders,
#    and Natural Earth major/secondary highways, clipped to extent.
#    Shared by the spatial residual map and the diurnal animation gif.
# ---------------------------------------------------------------------
MAJOR_ROAD_TYPES = {"Major Highway", "Secondary Highway"}


@functools.lru_cache(maxsize=8)
def _load_highway_geometries(extent):
    """extent: (lon_min, lon_max, lat_min, lat_max), rounded for cache hits."""
    lon_min, lon_max, lat_min, lat_max = extent
    shp_path = shpreader.natural_earth(resolution="10m", category="cultural", name="roads")
    reader = shpreader.Reader(shp_path)
    geoms = []
    for rec in reader.records():
        if rec.attributes.get("type") not in MAJOR_ROAD_TYPES:
            continue
        bx0, by0, bx1, by1 = rec.geometry.bounds
        if bx1 < lon_min or bx0 > lon_max or by1 < lat_min or by0 > lat_max:
            continue
        geoms.append((rec.geometry, rec.attributes["type"]))
    return geoms


def _add_basemap(ax, extent, highways=True):
    """extent: (lon_min, lon_max, lat_min, lat_max)."""
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", "50m"),
                    facecolor="#dce9f5", zorder=0)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"),
                    facecolor="#f5f2ea", zorder=0)
    ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "50m"),
                    edgecolor="0.65", facecolor="none", linewidth=0.6, zorder=1)
    ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "50m"),
                    edgecolor="0.35", facecolor="none", linewidth=1.0, zorder=1)
    ax.coastlines(resolution="50m", color="0.35", linewidth=0.8, zorder=1)
    if highways:
        cache_key = tuple(round(v, 2) for v in extent)
        for geom, road_type in _load_highway_geometries(cache_key):
            major = road_type == "Major Highway"
            ax.add_geometries([geom], crs=ccrs.PlateCarree(), facecolor="none",
                               edgecolor="#c0392b" if major else "#e08e45",
                               linewidth=0.9 if major else 0.5, alpha=0.8, zorder=2)
    return ax


def _highway_legend_handles():
    return [Line2D([0], [0], color="#c0392b", lw=1.6, label="Major highway"),
            Line2D([0], [0], color="#e08e45", lw=1.2, label="Secondary highway")]


# ---------------------------------------------------------------------
# 5b. Spatial residual map across the AirNow stations, on a real
#     cartopy basemap with highways for geographic context.
# ---------------------------------------------------------------------
def spatial_residual_map(station_df, lat_col="latitude", lon_col="longitude",
                          residual_col="mean_residual", units="ppb",
                          model_name="model", pad=1.0):
    """
    station_df: one row per station with lat, lon, and a residual summary
    (e.g. mean pred-obs over the test period).
    """
    extent = (
        station_df[lon_col].min() - pad, station_df[lon_col].max() + pad,
        station_df[lat_col].min() - pad, station_df[lat_col].max() + pad,
    )
    fig = plt.figure(figsize=(9, 8.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    _add_basemap(ax, extent)

    vmax = np.nanpercentile(np.abs(station_df[residual_col]), 95)
    sc = ax.scatter(station_df[lon_col], station_df[lat_col], c=station_df[residual_col],
                     cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=60, edgecolor="0.25",
                     linewidth=0.4, transform=ccrs.PlateCarree(), zorder=4)
    ax.set_title(f"{model_name}: spatial pattern of mean residual (pred - obs)\n"
                 f"{len(station_df)} AirNow stations, test period")
    cb = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.03)
    cb.set_label(f"Mean residual ({units})")
    ax.legend(handles=_highway_legend_handles(), loc="lower left", frameon=True, fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------
# 6. Diurnal hour-of-day animation gif over the real AirNow station
#    network, with a cartopy basemap (coastlines, state/province
#    borders) and Natural Earth major/secondary highways.
# ---------------------------------------------------------------------
def diurnal_animation_gif(frame_df, out_path, lat_col="latitude", lon_col="longitude",
                           hour_col="hour", value_col="value", units="ppb",
                           title="AirNow network diurnal NO$_2$ cycle", fps=2, pad=1.0):
    """
    frame_df: rows of (station lat, lon, hour, value) -- one animation
    frame per hour-of-day, averaged across the test period.
    """
    hours = sorted(frame_df[hour_col].unique())
    vmin, vmax = frame_df[value_col].quantile([0.02, 0.98])
    extent = (
        frame_df[lon_col].min() - pad, frame_df[lon_col].max() + pad,
        frame_df[lat_col].min() - pad, frame_df[lat_col].max() + pad,
    )

    fig = plt.figure(figsize=(8.5, 8.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    _add_basemap(ax, extent)

    all_stations = frame_df[[lat_col, lon_col]].drop_duplicates()
    ax.scatter(all_stations[lon_col], all_stations[lat_col], c="0.5", s=10, alpha=0.35,
               transform=ccrs.PlateCarree(), zorder=3, label="AirNow station")

    h0 = frame_df[frame_df[hour_col] == hours[0]]
    sc = ax.scatter(h0[lon_col], h0[lat_col], c=h0[value_col], cmap="magma_r",
                     vmin=vmin, vmax=vmax, s=85, edgecolor="0.2", linewidth=0.5,
                     transform=ccrs.PlateCarree(), zorder=4)
    cb = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.03)
    cb.set_label(f"NO$_2$ ({units})")
    ax.legend(handles=_highway_legend_handles(), loc="lower left", frameon=True, fontsize=8)
    txt = ax.set_title(f"{title}\nHour {hours[0]:02d}:00 UTC  (n={len(h0)} stations)")

    def update(frame_hour):
        h = frame_df[frame_df[hour_col] == frame_hour]
        sc.set_offsets(np.column_stack([h[lon_col], h[lat_col]]))
        sc.set_array(h[value_col].to_numpy())
        txt.set_text(f"{title}\nHour {frame_hour:02d}:00 UTC  (n={len(h)} stations)")
        return sc, txt

    ani = animation.FuncAnimation(fig, update, frames=hours, blit=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(out_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    _autocrop_gif(out_path)
    return out_path


def _autocrop_gif(path, margin=12):
    """FuncAnimation can't apply bbox_inches='tight' per frame, so the saved
    gif carries the cartopy GeoAxes' fixed layout padding. Crop every frame
    to the content bbox found in frame 0 (layout is identical across frames)."""
    from PIL import Image, ImageChops

    with Image.open(path) as im:
        durations = []
        frames = []
        try:
            while True:
                frames.append(im.convert("RGB"))
                durations.append(im.info.get("duration", 500))
                im.seek(im.tell() + 1)
        except EOFError:
            pass

    bg = Image.new("RGB", frames[0].size, "white")
    diff = ImageChops.difference(frames[0], bg)
    bbox = diff.getbbox()
    if bbox is None:
        return
    w, h = frames[0].size
    bbox = (max(bbox[0] - margin, 0), max(bbox[1] - margin, 0),
             min(bbox[2] + margin, w), min(bbox[3] + margin, h))

    cropped = [f.crop(bbox) for f in frames]
    cropped[0].save(path, save_all=True, append_images=cropped[1:],
                     duration=durations, loop=0)


# ---------------------------------------------------------------------
# 7. Ablation study chart -- the real 4-tier x 2-model comparison
# ---------------------------------------------------------------------
def ablation_study_chart(results_df, tier_col="tier", n_features_col="n_features",
                          model_col="model", val_col="val_r2", test_col="test_r2"):
    """
    results_df columns: tier, n_features, model, val_r2, test_r2
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    tiers = results_df[tier_col].unique()
    x = np.arange(len(tiers))
    width = 0.18
    models = results_df[model_col].unique()

    for m_idx, model in enumerate(models):
        sub = results_df[results_df[model_col] == model].set_index(tier_col).reindex(tiers)
        color = MODEL_COLORS.get(model, None)
        offset = (m_idx - (len(models) - 1) / 2) * 2 * width
        ax.bar(x + offset - width / 2, sub[val_col], width, color=color, alpha=0.55,
               label=f"{model} (val)" if m_idx == 0 or True else None, hatch="//")
        ax.bar(x + offset + width / 2, sub[test_col], width, color=color, alpha=0.95,
               label=f"{model} (test)")

    labels = [f"{t}\n(n={n})" for t, n in
              results_df.drop_duplicates(tier_col)[[tier_col, n_features_col]].values]
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("R$^2$")
    ax.set_title("Feature ablation: R$^2$ by tier and model\n(lighter/hatched = val, solid = test)")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


_TIER_LABELS = {
    "15_baseline": "15 baseline",
    "19_merra2": "19 (+MERRA2)",
    "25_era5": "25 (+ERA5)",
    "27_traffic": "27 (+traffic)",
}


def ablation_study_chart_real():
    """Full 4-tier x 2-model grid from outputs/ablation_grid/summary.json,
    produced by scripts/train_ablation_grid.py -- every cell trained through
    the same production pipeline (training.train_model_from_csv), so all 8
    are directly comparable. Falls back to the two tiers that happen to match
    the current outputs/{family}/evaluation_metrics.json if the full grid
    hasn't been run yet."""
    summary_path = ROOT / "outputs" / "ablation_grid" / "summary.json"
    if summary_path.exists():
        grid = json.loads(summary_path.read_text())
        rows = [(_TIER_LABELS[r["tier"]], r["n_features"], r["model"], r["val_r2"], r["test_r2"])
                for r in grid]
    else:
        rows = []
        for family, tier_label, n_features in [
            ("gnn_mamba", "15 baseline", 15),
            ("gnn_transformer", "27 (+traffic)", 27),
        ]:
            d = json.loads((ROOT / "outputs" / family / "evaluation_metrics.json").read_text())
            rows.append((tier_label, n_features, family,
                         d["metrics"]["validation"]["r2"], d["metrics"]["test"]["r2"]))
    df = pd.DataFrame(rows, columns=["tier", "n_features", "model", "val_r2", "test_r2"])
    return ablation_study_chart(df)


# ---------------------------------------------------------------------
# 8. Epoch vs. loss curves for both models, from their real training
#    histories (outputs/<family>/training_artifacts.json). Side-by-side
#    since GNN-Mamba's HGBR trains for hundreds of iterations while
#    GNN-Transformer's MLP early-stops within a few dozen.
# ---------------------------------------------------------------------
def loss_curve_comparison():
    display_names = {"gnn_transformer": "GNN-Transformer", "gnn_mamba": "GNN-Mamba"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, family in zip(axes, ["gnn_transformer", "gnn_mamba"]):
        artifacts = json.loads((ROOT / "outputs" / family / "training_artifacts.json").read_text())
        t = artifacts["training"]
        train_h, val_h = t["train_loss_history"], t["val_loss_history"]
        best_i = artifacts["best_iteration"]
        epochs = np.arange(1, len(train_h) + 1)
        color = MODEL_COLORS[family]

        ax.plot(epochs, train_h, color=color, lw=1.6, alpha=0.55, label="Train RMSE")
        ax.plot(epochs, val_h, color=color, lw=1.8, label="Val RMSE")
        ax.axvline(best_i, color="crimson", lw=1.1, ls="--",
                   label=f"Best epoch {best_i}\n(val={val_h[best_i - 1]:.3f} ppb)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("RMSE (ppb)")
        ax.set_title(display_names[family], color=color)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Training curves: epoch vs. RMSE", fontweight="bold")
    fig.tight_layout()
    return fig


# =======================================================================
# Real-data runner -- builds the full diagnostic set from the project's
# actual trained-model outputs. No synthetic data.
# =======================================================================
def _load_predictions(model_family, station_lut):
    df = pd.read_csv(ROOT / "outputs" / model_family / "predictions_test.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["lat_r"] = df["latitude"].round(4)
    df["lon_r"] = df["longitude"].round(4)
    df = df.merge(station_lut, on=["lat_r", "lon_r"], how="left").drop(columns=["lat_r", "lon_r"])
    return df


_AIRNOW_RAW_DIR = Path("/mnt/data3/AirNow")


def _load_airnow_day(date_str):
    """Raw AirNow ground-truth for one full day (date_str like '20240705'),
    independent of the TEMPO co-location that builds modeling_dataframe.csv.
    TEMPO is geostationary and only scans North America in daylight, so every
    model-prediction export here only has rows for roughly 11:00-01:00 UTC;
    this raw file is the real, unfiltered ground network and genuinely covers
    all 24 hours, which is what makes a true full-day gif/diurnal plot possible."""
    import netCDF4 as nc4

    with nc4.Dataset(_AIRNOW_RAW_DIR / f"airnow_no2_{date_str}.nc") as ds:
        no2 = np.array(ds.variables["no2"][:])  # (24, n_site)
        lat = np.array(ds.variables["latitude"][:])
        lon = np.array(ds.variables["longitude"][:])
        site_name = [str(s) for s in ds.variables["site_name"][:]]

    hour_idx, site_idx = np.where(np.isfinite(no2))
    return pd.DataFrame({
        "station_id": [site_name[i] for i in site_idx],
        "latitude": lat[site_idx],
        "longitude": lon[site_idx],
        "hour": hour_idx,
        "value": no2[hour_idx, site_idx],
    })


def main():
    out_dir = ROOT / "outputs" / "figures" / "tempo_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # tier2_core15_1h is only used here as a station_id <-> lat/lon lookup --
    # it is a *different, weaker* model checkpoint (train_ablation.py's
    # separate GNN-Mamba-Temporal run, test R2=0.33) than the production
    # gnn_mamba model (test R2=0.64) used for every plot below, so its own
    # predictions are never plotted here.
    station_lut = (
        pd.read_parquet(ROOT / "outputs" / "runs" / "tier2_core15_1h" / "predictions.parquet")
        [["station_id", "latitude", "longitude"]].drop_duplicates()
    )
    station_lut["lat_r"] = station_lut["latitude"].round(4)
    station_lut["lon_r"] = station_lut["longitude"].round(4)
    station_lut = station_lut[["station_id", "lat_r", "lon_r"]]

    mamba = _load_predictions("gnn_mamba", station_lut)
    transformer = _load_predictions("gnn_transformer", station_lut)

    # 1. Density scatter + head-to-head comparison
    density_scatter(mamba["y_true"], mamba["y_pred"], model_name="GNN-Mamba").savefig(
        out_dir / "1_density_scatter_gnn_mamba.png")
    model_comparison_scatter(mamba["y_true"], transformer["y_pred"], mamba["y_pred"]).savefig(
        out_dir / "1b_model_comparison_scatter.png")
    model_comparison_metrics_bar_real().savefig(out_dir / "1c_model_comparison_metrics.png")
    permutation_importance_bar("gnn_mamba").savefig(out_dir / "1d_permutation_importance_gnn_mamba.png")
    permutation_importance_bar("gnn_transformer").savefig(out_dir / "1d_permutation_importance_gnn_transformer.png")
    taylor_diagram(mamba["y_true"], {
        "GNN-Transformer": transformer["y_pred"], "GNN-Mamba": mamba["y_pred"],
    }).savefig(out_dir / "1e_taylor_diagram.png", bbox_inches="tight")

    # 2. Continuous timeseries for a well-covered LA station, real
    #    gnn_mamba predictions (gap-tolerant -- see continuous_timeseries docstring)
    la_station = "Los Angeles - N. Main Street"
    continuous_timeseries(mamba, la_station).savefig(out_dir / "2_continuous_timeseries.png")

    # 3. Diurnal cycle for one real day with full 24h coverage (2024-07-05):
    #    raw AirNow ground truth (all 24 hours, unfiltered by TEMPO
    #    co-location) vs. real GNN-Mamba predictions wherever the model
    #    actually has them that day (it structurally cannot predict outside
    #    ~11:00-01:00 UTC -- TEMPO is geostationary and has no nighttime
    #    retrievals over North America, so those hours have no model input).
    featured_day = "2024-07-05"
    airnow_day = _load_airnow_day(featured_day.replace("-", ""))
    mamba_day_preds = mamba.loc[
        mamba["timestamp"].dt.date == pd.Timestamp(featured_day).date(),
        ["station_id", "hour", "y_pred"],
    ]
    diurnal_day = airnow_day.rename(columns={"value": "y_true"}).merge(
        mamba_day_preds, on=["station_id", "hour"], how="left")
    diurnal_cycle(
        diurnal_day, model_name="GNN-Mamba",
        title=f"Diurnal cycle, {featured_day}\n"
              f"(Observed = raw AirNow, 24h; GNN-Mamba = hours with TEMPO input)",
    ).savefig(out_dir / "3_diurnal_cycle.png")

    # 4. Extreme-episode stress test
    extreme_episode_stress_test(mamba["y_true"], mamba["y_pred"], model_name="GNN-Mamba").savefig(
        out_dir / "4_extreme_episode.png")

    # 5. Spatial residual map -- real 194-station AirNow network, cartopy + highways
    mamba["residual"] = mamba["y_pred"] - mamba["y_true"]
    station_df = mamba.groupby("station_id").agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        mean_residual=("residual", "mean"),
    ).reset_index()
    spatial_residual_map(station_df, model_name="GNN-Mamba").savefig(
        out_dir / "5_spatial_residual_map.png", bbox_inches="tight")

    # 6. Ablation study (real tiered results)
    ablation_study_chart_real().savefig(out_dir / "6_ablation_study.png")

    # 6b. Epoch vs. loss curves, real training histories for both models
    loss_curve_comparison().savefig(out_dir / "6b_loss_curves.png")

    # 7. Diurnal cartopy animation -- real raw-AirNow hourly NO2 for the same
    #    featured full-coverage day, all 24 real hours, with highways +
    #    station markers (see _load_airnow_day docstring for why this needs
    #    the raw file rather than any model's prediction export).
    gif_path = diurnal_animation_gif(
        airnow_day, out_dir / "7_diurnal_animation.gif",
        title=f"AirNow network diurnal NO$_2$ cycle -- {featured_day}",
    )
    print("Saved animation:", gif_path)

    print("All real-data plots written to", out_dir)


if __name__ == "__main__":
    main()
