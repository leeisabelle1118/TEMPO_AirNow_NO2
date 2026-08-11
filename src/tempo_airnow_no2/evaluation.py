import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data_loading import DEFAULT_TIME_COL
from .splits import STRICT_SPLIT_WINDOWS, split_by_date_ranges

# ── plot theme shared with plot_results.py ──────────────────────────────────
_P = {
    "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
    "axes.edgecolor": "#8b949e",   "axes.labelcolor": "#e6edf3",
    "xtick.color": "#8b949e",      "ytick.color": "#8b949e",
    "text.color": "#e6edf3",       "grid.color": "#21262d",
    "grid.linewidth": 0.6,          "axes.grid": True,
    "font.family": "sans-serif",    "font.size": 10,
    "figure.dpi": 150,
}
_BG, _SURF, _TEXT, _MUTED, _RED = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#f47067"

# ── feature domain taxonomy ─────────────────────────────────────────────────
FEATURE_DOMAINS: dict[str, set[str]] = {
    "Satellite": {
        "tempo_no2", "tempo_local_max", "tempo_local_spatial_variance",
    },
    "ERA5 Meteorology": {"blh", "thermal_inversion_proxy", "u10", "v10", "t2m", "d2m", "sp", "tcc"},
    "Solar":            {"solar_zenith_angle"},
    "Geographic/Static": {
        "traffic_proximity_index", "distance_to_major_road_km",
        "pop", "elev", "distance_to_coast_km", "wc_built",
    },
    "Temporal/Cyclical": {"hour_sin", "hour_cos", "day_of_week_sin", "is_weekend"},
}
_DOMAIN_COLORS = {
    "Satellite":        "#4f8ef7",
    "ERA5 Meteorology": "#7ecfb3",
    "Solar":            "#c678dd",
    "Geographic/Static":"#f47067",
    "Temporal/Cyclical":"#c9a84c",
    "Other":            "#8b949e",
}
_DOMAIN_ORDER = [
    "Satellite", "ERA5 Meteorology", "Solar", "Geographic/Static", "Temporal/Cyclical", "Other"
]

# ── 22-predictor display groups (12 rows, each tuple: display_name, feature_keys, category) ──
PREDICTOR_GROUPS: list[tuple[str, list[str], str]] = [
    ("tempo_no2 + local stats",           ["tempo_no2", "tempo_local_max", "tempo_local_spatial_variance"], "Satellite"),
    ("blh + thermal inversion",           ["blh", "thermal_inversion_proxy"],              "Meteorology"),
    ("u10 / v10 (Wind Vectors)",          ["u10", "v10"],                                  "Meteorology"),
    ("t2m / d2m (Temp/Dewpoint)",         ["t2m", "d2m"],                                  "Meteorology"),
    ("sp (Surface Pressure)",             ["sp"],                                           "Meteorology"),
    ("tcc (Total Cloud Cover)",           ["tcc"],                                          "Meteorology"),
    ("solar_zenith_angle",                ["solar_zenith_angle"],                          "Photochemistry"),
    ("traffic proximity + road dist",     ["traffic_proximity_index", "distance_to_major_road_km"], "Static/Spatial"),
    ("pop / elev (Geography)",            ["pop", "elev"],                                 "Static/Spatial"),
    ("coast dist / urban (wc_built)",     ["distance_to_coast_km", "wc_built"],            "Static/Spatial"),
    ("hour_sin / hour_cos",              ["hour_sin", "hour_cos"],                         "Temporal"),
    ("day_of_week_sin / is_weekend",     ["day_of_week_sin", "is_weekend"],                "Temporal"),
]

# ── predictor data-source provenance table ──────────────────────────────────
# Columns: (domain, active_variables, dataset_product, provider, spatial_resolution)
_DATA_SOURCES: list[tuple[str, ...]] = [
    ("Satellite",         "tempo_no2, tempo_local_max, tempo_local_spatial_variance",  "TEMPO NO2 L3 V03",         "NASA / GSFC",               "~4.75 × 4.75 km"),
    ("ERA5 Meteorology",  "blh, thermal_inversion_proxy, u10, v10, t2m, d2m, sp, tcc", "ERA5 Hourly Reanalysis",   "ECMWF / Copernicus CDS",    "0.25° (~25 km)"),
    ("Solar",             "solar_zenith_angle",                                        "Astronomical / ERA5",      "USNO / ECMWF",              "Point / 0.25°"),
    ("Geographic/Static", "traffic_proximity_index, distance_to_major_road_km, pop, elev, distance_to_coast_km, wc_built",
                                                                                        "AADT, OSM, DEM, GHS, CCI", "FHWA / OSM / USGS / JRC",   "Station / buffer"),
    ("Temporal/Cyclical", "hour_sin, hour_cos, day_of_week_sin, is_weekend",           "Derived from timestamp",   "— (engineered features)",   "Hourly"),
    ("Target",            "airnow_no2",                                               "AirNow Monitoring Network","US EPA AirNow",             "Point obs., hourly (ppb)"),
]


def compute_permutation_importance(
    model,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    feature_columns: list[str],
    baseline_rmse: float,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Permutation Feature Importance on the validation split.

    For each feature: permute its column n_repeats times, run model.predict,
    average the resulting ΔRMSE over repeats.
    Returns DataFrame[feature, importance_delta_rmse] sorted descending.
    Operates on sklearn Pipelines using numpy on available hardware.
    """
    rng = np.random.default_rng(42)
    x_work = x_val.copy()
    results = []
    for feature in feature_columns:
        if feature not in x_work.columns:
            results.append({"feature": feature, "importance_delta_rmse": 0.0})
            continue
        original_col = x_work[feature].to_numpy().copy()
        deltas = []
        for _ in range(n_repeats):
            x_work[feature] = rng.permutation(original_col)
            perm_rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(x_work))))
            deltas.append(perm_rmse - baseline_rmse)
        x_work[feature] = original_col  # restore before next feature
        results.append({"feature": feature, "importance_delta_rmse": float(np.mean(deltas))})
    return (
        pd.DataFrame(results)
        .sort_values("importance_delta_rmse", ascending=False)
        .reset_index(drop=True)
    )


def plot_feature_importance(
    importance_df: pd.DataFrame,
    model_family: str,
    outputs_dir: Path,
) -> Path:
    """Horizontal bar chart of PFI ΔRMSE scores with % of total |ΔRMSE| labels."""
    out_path = Path(outputs_dir) / "feature_importance.png"
    with plt.rc_context(_P):
        df = importance_df.sort_values("importance_delta_rmse", ascending=True)
        vals = df["importance_delta_rmse"].to_numpy()
        total_abs = max(np.abs(vals).sum(), 1e-10)
        pcts = np.abs(vals) / total_abs * 100
        colors = [_domain_color(f) for f in df["feature"]]

        fig, ax = plt.subplots(figsize=(12.5, max(5, len(df) * 0.42)))
        bars = ax.barh(df["feature"].tolist(), vals, color=colors, alpha=0.85, edgecolor="#8b949e", linewidth=0.8)
        ax.axvline(0, color=_RED, linewidth=1.5, linestyle="--", label="baseline (ΔRMSE = 0)")
        ax.set_xlabel("Importance (ΔRMSE vs baseline)", fontsize=12, fontweight="bold")
        ax.set_title(f"{model_family} — Permutation Feature Importance (validation split)", fontsize=14, fontweight="bold", pad=15)
        ax.tick_params(axis="both", labelsize=10)
        ax.legend(fontsize=10, loc="lower right", framealpha=0.9)
        ax.grid(True, axis="x", alpha=0.2, linestyle=":", linewidth=0.5)

        ax.autoscale_view()
        xlim = ax.get_xlim()
        x_range = xlim[1] - xlim[0]
        for bar, val, pct in zip(bars, vals, pcts):
            x_label = val + 0.012 * x_range
            ax.text(x_label, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.4f}  ({pct:.1f}%)",
                    va="center", ha="left", fontsize=8.5, fontweight="bold", color=_TEXT)

        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=_DOMAIN_COLORS[d], alpha=0.85, edgecolor="#8b949e", linewidth=0.5)
            for d in _DOMAIN_ORDER if d in _DOMAIN_COLORS
        ]
        legend = ax.legend(handles, _DOMAIN_ORDER, title="Domain", fontsize=9,
                  title_fontsize=10, loc="lower right", framealpha=0.9)
        legend.get_frame().set_edgecolor("#8b949e")
        legend.get_frame().set_linewidth(0.8)
        ax.set_xlim(xlim[0], xlim[1] + 0.18 * x_range)  # headroom for labels
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return out_path


def plot_feature_inventory(
    feature_columns: list[str],
    model_family: str,
    outputs_dir: Path,
) -> Path:
    """Show ALL schema predictors: active (full color) vs available-but-inactive (greyed)."""
    out_path = Path(outputs_dir) / "feature_inventory.png"
    active_set = set(feature_columns)

    # Build full ordered list from schema; append any extra active features at bottom
    ordered: list[tuple[str, str, bool]] = []  # (feature, domain, is_active)
    seen: set[str] = set()
    for domain in _DOMAIN_ORDER:
        if domain == "Other":
            continue
        for f in sorted(FEATURE_DOMAINS.get(domain, set())):
            ordered.append((f, domain, f in active_set))
            seen.add(f)
    for f in feature_columns:
        if f not in seen:
            ordered.append((f, "Other", True))

    features = [f for f, _, _ in ordered]
    domains  = [d for _, d, _ in ordered]
    actives  = [a for _, _, a in ordered]
    bar_colors = [_DOMAIN_COLORS.get(d, _MUTED) if a else "#2a2f3a"
                  for d, a in zip(domains, actives)]

    n = len(features)
    with plt.rc_context(_P):
        fig, ax = plt.subplots(figsize=(13, max(6, n * 0.36)))
        y_pos = list(range(n))
        ax.barh(y_pos, [1.0] * n, color=bar_colors, alpha=0.85, edgecolor="#8b949e", height=0.75, linewidth=0.6)
        ax.set_xlim(0, 1.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=9.5, fontweight="bold")
        for tick, active in zip(ax.get_yticklabels(), actives):
            tick.set_color(_TEXT if active else _MUTED)
        ax.set_xticks([])
        ax.grid(False)
        ax.set_title(
            f"{model_family} — Predictor Inventory  ■ Active  □ Available (Not in This Run)",
            fontsize=15,
            fontweight="bold",
            pad=18,
        )

        # Right-side domain group annotations with active/total count
        current_domain, group_start = None, 0
        boundaries: list[tuple[str, int, int]] = []
        for i, (_, d, _) in enumerate(ordered):
            if d != current_domain:
                if current_domain is not None:
                    boundaries.append((current_domain, group_start, i - 1))
                current_domain, group_start = d, i
        if current_domain:
            boundaries.append((current_domain, group_start, n - 1))

        for domain, start, end in boundaries:
            mid = (start + end) / 2.0
            n_active = sum(1 for _, d, a in ordered[start : end + 1] if a)
            n_total  = end - start + 1
            color = _DOMAIN_COLORS.get(domain, _MUTED)
            ax.text(1.06, mid, f"{domain}  {n_active}/{n_total}",
                    va="center", ha="left", fontsize=9.5, color=color, fontweight="bold")
            if start > 0:
                ax.axhline(start - 0.5, color=_MUTED, linewidth=0.5, linestyle=":", alpha=0.5)

        active_domains_seen = dict.fromkeys(domains)
        handles = [plt.Rectangle((0, 0), 1, 1,
                                  facecolor=_DOMAIN_COLORS.get(d, _MUTED), alpha=0.85, edgecolor="#8b949e", linewidth=0.6)
                   for d in active_domains_seen]
        legend = ax.legend(handles, list(active_domains_seen), title="Domain",
                  fontsize=10, title_fontsize=11, loc="lower right", framealpha=0.92)
        legend.get_frame().set_edgecolor("#8b949e")
        legend.get_frame().set_linewidth(1.0)
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return out_path


def _domain_color(feature: str) -> str:
    for domain, members in FEATURE_DOMAINS.items():
        if feature in members:
            return _DOMAIN_COLORS[domain]
    return _DOMAIN_COLORS["Other"]


def plot_data_sources(
    feature_columns: list[str],
    outputs_dir: Path,
) -> Path:
    """Styled table figure listing all predictor data sources and their providers."""
    import matplotlib.colors as mcolors

    out_path = Path(outputs_dir) / "data_sources.png"
    active_set = set(feature_columns)

    col_headers = ["Domain", "Variables", "Dataset / Product", "Provider", "Spatial Resolution"]
    cell_text, cell_colors = [], []
    for domain, variables, dataset, provider, resolution in _DATA_SOURCES:
        # Resolve domain color
        domain_key = next(
            (k for k in _DOMAIN_ORDER if k != "Other" and k.lower() in domain.lower()), "Other"
        )
        hex_c = _DOMAIN_COLORS.get(domain_key, _MUTED)
        r, g, b = mcolors.hex2color(hex_c)
        cell_text.append([domain, variables, dataset, provider, resolution])
        cell_colors.append([(r, g, b, 0.22)] * len(col_headers))

    with plt.rc_context(_P):
        fig, ax = plt.subplots(figsize=(19, len(_DATA_SOURCES) * 1.15 + 2.0))
        ax.axis("off")
        fig.patch.set_facecolor(_BG)

        tbl = ax.table(
            cellText=cell_text,
            colLabels=col_headers,
            cellColours=cell_colors,
            cellLoc="left",
            loc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1.0, 3.8)

        # Header row style
        for j in range(len(col_headers)):
            cell = tbl[(0, j)]
            cell.set_facecolor("#1f2937")
            cell.get_text().set_color(_TEXT)
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(12)
            cell.set_edgecolor("#4f8ef7")
            cell.set_linewidth(1.3)

        # Data row style
        for i in range(1, len(_DATA_SOURCES) + 1):
            for j in range(len(col_headers)):
                cell = tbl[(i, j)]
                cell.get_text().set_color(_TEXT)
                cell.get_text().set_fontsize(11)
                cell.set_edgecolor("#30363d")
                cell.set_linewidth(0.8)
                # Alternating row background for better readability
                if i % 2 == 0:
                    cell.set_facecolor((79/255, 142/255, 247/255, 0.08))
                else:
                    cell.set_facecolor((50/255, 50/255, 50/255, 0.03))

        ax.set_title("Predictor Data Sources & Attribution",
                     fontsize=17, color=_TEXT, pad=25, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", facecolor=_BG, dpi=150)
        plt.close(fig)
    return out_path


def plot_predictor_importance_table(
    importance_df: pd.DataFrame,
    model_family: str,
    outputs_dir: Path,
) -> Path:
    """Table-style bar chart: feature name | category | relative importance bar + %."""
    import matplotlib.colors as mcolors
    from matplotlib.patches import Rectangle

    out_path = Path(outputs_dir) / "predictor_importance_table.png"
    imp_map = dict(zip(importance_df["feature"], importance_df["importance_delta_rmse"]))

    rows: list[dict] = []
    total_n = 0
    for display_name, features, category in PREDICTOR_GROUPS:
        score = sum(abs(imp_map.get(f, 0.0)) for f in features)
        rows.append({"name": display_name, "category": category, "score": score})
        total_n += len(features)
    rows.sort(key=lambda r: r["score"], reverse=True)
    max_score = rows[0]["score"] if rows and rows[0]["score"] > 0 else 1.0

    _CAT_COLORS = {
        "Satellite":       "#4f8ef7",
        "Meteorology":     "#7ecfb3",
        "Photochemistry":  "#c678dd",
        "Static/Spatial":  "#f47067",
        "Temporal":        "#c9a84c",
    }
    n = len(rows)
    BAR_X, BAR_MAX_W = 62.0, 28.0

    with plt.rc_context(_P):
        fig, ax = plt.subplots(figsize=(14.5, max(7, n * 0.72 + 3.2)))
        fig.patch.set_facecolor(_BG)
        ax.set_facecolor(_BG)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.8, n + 1.2)
        ax.invert_yaxis()
        ax.axis("off")

        # Column headers
        for x, label in [(1.5, "Predictor Feature"), (43, "Category"),
                         (BAR_X, "Relative Importance (Δ RMSE Impact)")]:
            ax.text(x, -0.2, label, fontsize=12, color=_TEXT,
                    fontweight="bold", va="center",
                    fontfamily="monospace" if x < 10 else "sans-serif")
        ax.plot([0.5, 99.5], [0.22, 0.22], color="#4f8ef7", linewidth=1.2)

        for i, row in enumerate(rows):
            y = i + 0.72
            pct = row["score"] / max_score * 100 if max_score > 0 else 0.0
            cat_col = _CAT_COLORS.get(row["category"], _MUTED)

            # Alternating row tint
            if i % 2 == 0:
                ax.add_patch(Rectangle((0.2, y - 0.44), 99.6, 0.84,
                                       facecolor="#ffffff07", edgecolor="none"))

            ax.text(1.5, y, row["name"],
                    fontsize=10.5, color=_TEXT, va="center", fontfamily="monospace", fontweight="bold")
            ax.text(43, y, row["category"],
                    fontsize=10.5, color=cat_col, va="center", fontweight="bold")

            # Background track
            ax.add_patch(Rectangle((BAR_X, y - 0.22), BAR_MAX_W, 0.44,
                                   facecolor="#2a2f3a", edgecolor="none"))
            # Filled bar
            bar_w = max(pct / 100 * BAR_MAX_W, 0.0)
            if bar_w > 0:
                r, g, b = mcolors.hex2color(_TEXT)
                ax.add_patch(Rectangle((BAR_X, y - 0.22), bar_w, 0.44,
                                       facecolor=(r, g, b, 0.13),
                                       edgecolor=_TEXT, linewidth=0.7))
            ax.text(BAR_X + BAR_MAX_W + 1.0, y, f"{pct:.0f}%",
                    fontsize=10.5, color=_TEXT, va="center", fontweight="bold")
            if pct > 3:
                ax.text(BAR_X + BAR_MAX_W + 8.0, y,
                        f"(P: {row['score']:.4f})",
                        fontsize=8.5, color=_MUTED, va="center", fontweight="bold")

        ax.plot([0.5, 99.5], [n + 0.22, n + 0.22], color="#4f8ef7", linewidth=1.2)
        ax.text(1.5, n + 0.7,
                f"Total Feature Count: {total_n} Predictors",
                fontsize=10.5, color=_TEXT, va="center", fontweight="bold")
        ax.set_title(f"{model_family} — Predictor Importance Table",
                     fontsize=15, color=_TEXT, pad=15, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", facecolor=_BG, dpi=150)
        plt.close(fig)
    return out_path


def _reindex_to_hourly_grid(
    df: pd.DataFrame,
    timestamp_col: str,
) -> pd.DataFrame:
    """Network-mean the predictions onto a continuous hourly grid.

    Missing hours become NaN rows so matplotlib line plots show clean gaps
    instead of diagonal interpolations across data holes.
    """
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    df = df.dropna(subset=[timestamp_col])
    grid = pd.date_range(
        start=df[timestamp_col].min().floor("h"),
        end=df[timestamp_col].max().ceil("h"),
        freq="1h",
        tz="UTC",
    )
    numeric_cols = [c for c in ("y_true", "y_pred") if c in df.columns]
    hourly = (
        df.set_index(timestamp_col)[numeric_cols]
        .resample("1h")
        .mean()
        .reindex(grid)
    )
    hourly.index.name = timestamp_col
    return hourly.reset_index()


def plot_timeseries_predictions(
    pred_csv: str | Path,
    model_family: str,
    outputs_dir: Path,
    timestamp_col: str = "timestamp",
    plot_prefix: str = "3_",
) -> Path:
    """Network-average time-series plot with continuous hourly grid and gap breaks."""
    out_path = Path(outputs_dir) / f"{plot_prefix}actual_vs_predicted_timeseries.png"
    pred_df = pd.read_csv(pred_csv)
    hourly = _reindex_to_hourly_grid(pred_df, timestamp_col)
    ts = hourly[timestamp_col]
    with plt.rc_context(_P):
        fig, ax = plt.subplots(figsize=(15, 5))
        ax.plot(ts, hourly["y_true"], color=_MUTED, linewidth=1.2, label="Actual", alpha=0.9)
        ax.plot(ts, hourly["y_pred"], color="#4f8ef7", linewidth=1.2, label="Predicted", alpha=0.9)
        ax.set_title(f"{model_family} — Network Mean NO₂ (Test)", fontsize=16, fontweight="bold", pad=15)
        ax.set_ylabel("Mean NO₂ (ppb)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Date (UTC)", fontsize=13, fontweight="bold")
        ax.tick_params(axis="y", labelsize=11)
        ax.tick_params(axis="x", labelsize=10)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        ax.legend(fontsize=11, loc="upper right", framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle=":", linewidth=0.5)
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return out_path


def plot_scatter_actual_vs_pred(
    val_csv: str | Path,
    test_csv: str | Path,
    model_family: str,
    outputs_dir: Path,
    plot_prefix: str = "3_",
) -> Path:
    """Side-by-side scatter plots (validation | test) saved with customizable prefix."""
    out_path = Path(outputs_dir) / f"{plot_prefix}scatter_actual_vs_pred.png"
    splits = [("Validation (2024-06)", pd.read_csv(val_csv)),
              ("Test (2024-07 to 09)", pd.read_csv(test_csv))]
    with plt.rc_context(_P):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"{model_family} — Actual vs Predicted NO₂ (ppb)", fontsize=16, fontweight="bold", y=0.98)
        for ax, (label, df) in zip(axes, splits):
            lim = max(df["y_true"].max(), df["y_pred"].max()) * 1.05
            ax.scatter(df["y_true"], df["y_pred"], s=2.0, alpha=0.15, color="#4f8ef7", rasterized=True)
            ax.plot([0, lim], [0, lim], color=_RED, linewidth=1.5, linestyle="--")
            r2  = 1 - ((df["y_pred"] - df["y_true"])**2).sum() / max(
                  ((df["y_true"] - df["y_true"].mean())**2).sum(), 1e-10)
            mae = (df["y_pred"] - df["y_true"]).abs().mean()
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            ax.set_xlabel("Actual NO₂ (ppb)", fontsize=12, fontweight="bold")
            ax.set_ylabel("Predicted NO₂ (ppb)", fontsize=12, fontweight="bold")
            ax.set_title(f"{label}\nMAE={mae:.2f} ppb  R²={r2:.3f}", fontsize=12, fontweight="bold", pad=10)
            ax.tick_params(axis="both", labelsize=11)
            ax.grid(True, alpha=0.2, linestyle=":", linewidth=0.5)
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return out_path


def plot_residuals_over_time(
    val_csv: str | Path,
    test_csv: str | Path,
    model_family: str,
    outputs_dir: Path,
    timestamp_col: str = "timestamp",
    plot_prefix: str = "3_",
) -> Path:
    """Side-by-side hourly-reindexed residuals saved with customizable prefix."""
    out_path = Path(outputs_dir) / f"{plot_prefix}residuals_over_time.png"
    splits = [("Validation (2024-06)", val_csv), ("Test (2024-07 to 09)", test_csv)]
    with plt.rc_context(_P):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
        fig.suptitle(f"{model_family} — Residuals Over Time (Predicted − Actual, ppb)",
                     fontsize=16, fontweight="bold", y=0.98)
        for ax, (label, csv_path) in zip(axes, splits):
            pred_df = pd.read_csv(csv_path)
            hourly = _reindex_to_hourly_grid(pred_df, timestamp_col)
            hourly["residual"] = hourly["y_pred"] - hourly["y_true"]
            ts = hourly[timestamp_col]
            ax.plot(ts, hourly["residual"], color="#4f8ef7", linewidth=1.0, alpha=0.85)
            ax.axhline(0, color=_RED, linewidth=1.5, linestyle="--")
            ax.fill_between(ts, hourly["residual"], 0,
                            where=(hourly["residual"] > 0), color=_RED, alpha=0.12)
            ax.fill_between(ts, hourly["residual"], 0,
                            where=(hourly["residual"] < 0), color="#4f8ef7", alpha=0.12)
            bias = hourly["residual"].mean()
            ax.text(0.02, 0.97, f"mean bias = {bias:.3f} ppb",
                    transform=ax.transAxes, va="top", ha="left", fontsize=10, fontweight="bold", color=_TEXT,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor=_SURF, alpha=0.7, edgecolor=_MUTED, linewidth=0.5))
            ax.set_title(label, fontsize=12, fontweight="bold", pad=10)
            ax.set_ylabel("Residual (ppb)", fontsize=12, fontweight="bold")
            ax.set_xlabel("Date (UTC)", fontsize=12, fontweight="bold")
            ax.tick_params(axis="y", labelsize=11)
            ax.tick_params(axis="x", labelsize=10)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
            ax.grid(True, alpha=0.3, linestyle=":", linewidth=0.5)
        plt.tight_layout()
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return out_path


def evaluate_from_artifacts(
    dataset_csv: str | Path,
    model_path: str | Path,
    artifacts_path: str | Path,
    outputs_dir: str | Path,
    expected_model_family: str | None = None,
    run_diagnostics: bool = True,
    plot_prefix: str = "3_",
) -> dict:
    """Evaluate a trained model on validation and test splits and save outputs."""
    df = pd.read_csv(dataset_csv)
    artifacts = _read_json(artifacts_path)

    timestamp_col = artifacts.get("timestamp_column", DEFAULT_TIME_COL)
    target_col = artifacts.get("target_column", "airnow_no2")
    feature_columns = artifacts.get("feature_columns")
    model_family = artifacts.get("model_family")
    if not feature_columns:
        raise ValueError("Training artifacts are missing feature_columns.")
    if expected_model_family and model_family and model_family != expected_model_family:
        raise ValueError(
            "Model family mismatch between requested evaluation and training artifacts: "
            f"requested={expected_model_family}, artifacts={model_family}"
        )

    split = split_chronological_months(
        modeling_df=df,
        timestamp_col=timestamp_col,
        windows=STRICT_SPLIT_WINDOWS,
    )

    model = joblib.load(model_path)
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    validation = _predict_split(
        split_df=split["validation"],
        model=model,
        feature_columns=feature_columns,
        target_col=target_col,
        timestamp_col=timestamp_col,
        split_name="validation",
        outputs_dir=outputs_dir,
    )
    test = _predict_split(
        split_df=split["test"],
        model=model,
        feature_columns=feature_columns,
        target_col=target_col,
        timestamp_col=timestamp_col,
        split_name="test",
        outputs_dir=outputs_dir,
    )

    result = {
        "model_family": model_family,
        "target_column": target_col,
        "timestamp_column": timestamp_col,
        "feature_columns": feature_columns,
        "date_windows": split["windows"],
        "row_counts": {
            "validation": validation["row_count"],
            "test": test["row_count"],
        },
        "metrics": {
            "validation": validation["metrics"],
            "test": test["metrics"],
        },
        "predictions": {
            "validation": str(outputs_dir / "predictions_validation.csv"),
            "test": str(outputs_dir / "predictions_test.csv"),
        },
    }

    if run_diagnostics:
        # Prepare validation x/y using the same feature columns and NaN-drop logic
        val_df = split["validation"]
        x_val = val_df.reindex(columns=feature_columns).copy()
        for col in x_val.columns:
            x_val[col] = pd.to_numeric(x_val[col], errors="coerce")
        y_val = pd.to_numeric(val_df[target_col], errors="coerce")
        valid_mask = y_val.notna()
        x_val = x_val.loc[valid_mask].reset_index(drop=True)
        y_val = y_val.loc[valid_mask].reset_index(drop=True)

        baseline_rmse = result["metrics"]["validation"]["rmse"]
        importance_df = compute_permutation_importance(
            model=model,
            x_val=x_val,
            y_val=y_val,
            feature_columns=feature_columns,
            baseline_rmse=baseline_rmse,
        )
        importance_path = outputs_dir / "feature_importance.json"
        importance_path.write_text(
            json.dumps(importance_df.to_dict(orient="records"), indent=2),
            encoding="utf-8",
        )
        fi_plot  = plot_feature_importance(importance_df, model_family=model_family, outputs_dir=outputs_dir)
        pit_plot = plot_predictor_importance_table(importance_df, model_family=model_family, outputs_dir=outputs_dir)
        inv_plot = plot_feature_inventory(feature_columns, model_family=model_family, outputs_dir=outputs_dir)
        ds_plot  = plot_data_sources(feature_columns, outputs_dir=outputs_dir)
        result["diagnostics"] = {
            "feature_importance_json": str(importance_path),
            "feature_importance_plot": str(fi_plot),
            "predictor_importance_table": str(pit_plot),
            "feature_inventory_plot": str(inv_plot),
            "data_sources_plot": str(ds_plot),
        }
        ts_plot = plot_timeseries_predictions(
            pred_csv=result["predictions"]["test"],
            model_family=model_family,
            outputs_dir=outputs_dir,
            timestamp_col=timestamp_col,
            plot_prefix=plot_prefix,
        )
        result["diagnostics"]["timeseries_plot"] = str(ts_plot)
        scatter_plot = plot_scatter_actual_vs_pred(
            val_csv=result["predictions"]["validation"],
            test_csv=result["predictions"]["test"],
            model_family=model_family,
            outputs_dir=outputs_dir,
            plot_prefix=plot_prefix,
        )
        residuals_plot = plot_residuals_over_time(
            val_csv=result["predictions"]["validation"],
            test_csv=result["predictions"]["test"],
            model_family=model_family,
            outputs_dir=outputs_dir,
            timestamp_col=timestamp_col,
            plot_prefix=plot_prefix,
        )
        result["diagnostics"]["scatter_plot"]   = str(scatter_plot)
        result["diagnostics"]["residuals_plot"] = str(residuals_plot)

    (outputs_dir / "evaluation_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result


def _predict_split(
    split_df: pd.DataFrame,
    model,
    feature_columns: list[str],
    target_col: str,
    timestamp_col: str,
    split_name: str,
    outputs_dir: Path,
) -> dict:
    if target_col not in split_df.columns:
        raise ValueError(f"Target column '{target_col}' is missing in {split_name} split.")

    x = split_df.reindex(columns=feature_columns).copy()
    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")

    y_true = pd.to_numeric(split_df[target_col], errors="coerce")
    valid = y_true.notna()
    x = x.loc[valid].reset_index(drop=True)
    y_true = y_true.loc[valid].reset_index(drop=True)
    rows = split_df.loc[valid].reset_index(drop=True).copy()

    if x.empty:
        raise ValueError(f"{split_name} split has no valid rows after filtering target values.")

    y_pred = model.predict(x)

    pred_df = pd.DataFrame(
        {
            timestamp_col: pd.to_datetime(rows[timestamp_col], utc=True, errors="coerce").values,
            "y_true": y_true.values,
            "y_pred": y_pred,
        }
    )
    if "latitude" in rows.columns:
        pred_df["latitude"] = rows["latitude"].values
    if "longitude" in rows.columns:
        pred_df["longitude"] = rows["longitude"].values

    pred_path = outputs_dir / f"predictions_{split_name}.csv"
    pred_df.to_csv(pred_path, index=False)

    return {
        "row_count": int(len(pred_df)),
        "metrics": _regression_metrics(y_true, y_pred),
    }


def _regression_metrics(y_true, y_pred) -> dict:
    # R2 is undefined for n < 2; emit null in JSON-safe form to avoid broken metrics files.
    r2_value = None
    if len(y_true) >= 2:
        r2_value = float(r2_score(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_value,
    }


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_chronological_months(
    modeling_df: pd.DataFrame,
    timestamp_col: str,
    windows: dict[str, tuple[str, str]],
) -> dict[str, pd.DataFrame | dict[str, dict[str, str]]]:
    """Local compatibility wrapper around shared strict split utility."""
    return split_by_date_ranges(
        modeling_df=modeling_df,
        timestamp_col=timestamp_col,
        windows=windows,
    )
