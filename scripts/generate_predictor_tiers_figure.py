#!/usr/bin/env python3
"""Static predictor-tiers diagram for the ablation deliverables. No training
required -- built directly from config.ACTIVE_PREDICTORS prefixes, matching
the 4-tier grid actually run in train_ablation_grid.py (15 -> 19 -> 25 -> 27).

All four tiers were trained through the production pipeline
(training.train_model_from_csv / evaluation.evaluate_from_artifacts) for both
model families (gnn_transformer, gnn_mamba); the 27-tier run was promoted to
replace outputs/{family} and models/{family} since 27 features is the current
config.py production schema. See train_ablation_grid.py's module docstring.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.config import ACTIVE_PREDICTORS  # noqa: E402

TIERS = [
    ("Tier 1\n15_baseline", ACTIVE_PREDICTORS[:15], "#5b8def",
     "TEMPO (+lags/rolling) + calendar + lat/lon"),
    ("Tier 2\n19_merra2", ACTIVE_PREDICTORS[:19], "#2f9e6f",
     "+ MERRA2: sp, u_1000hpa, v_1000hpa, t_1000hpa"),
    ("Tier 3\n25_era5", ACTIVE_PREDICTORS[:25], "#9b59b6",
     "+ ERA5: d2m, tcc, u10, v10, t2m, blh"),
    ("Tier 4\n27_traffic", ACTIVE_PREDICTORS[:27], "#c9642c",
     "+ traffic: road_density, traffic_aadt\n(current production schema)"),
]


def wrap_list(items: list[str], width: int = 22) -> str:
    lines, cur = [], ""
    for item in items:
        candidate = f"{cur}, {item}" if cur else item
        if len(candidate) > width:
            lines.append(cur)
            cur = item
        else:
            cur = candidate
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def main() -> None:
    n = len(TIERS)
    col_w = 4.0
    fig, ax = plt.subplots(figsize=(4.6 * n, 8))
    ax.set_xlim(0, n * col_w + 0.6)
    ax.set_ylim(0, 10)
    ax.axis("off")

    box_w, box_h = 3.7, 8.6
    for i, (title, predictors, color, subtitle) in enumerate(TIERS):
        x0 = i * col_w + 0.3
        box = FancyBboxPatch(
            (x0, 0.6), box_w, box_h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.5, edgecolor=color, facecolor=color, alpha=0.12,
        )
        ax.add_patch(box)
        header = FancyBboxPatch(
            (x0, 8.0), box_w, 1.2,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=0, facecolor=color, alpha=1.0,
        )
        ax.add_patch(header)
        ax.text(x0 + box_w / 2, 8.6, title, ha="center", va="center",
                fontsize=13, fontweight="bold", color="white")
        ax.text(x0 + box_w / 2, 7.55, f"n = {len(predictors)} predictor(s)",
                ha="center", va="center", fontsize=10.5, fontweight="bold", color=color)
        ax.text(x0 + box_w / 2, 4.6, wrap_list(predictors), ha="center", va="center",
                fontsize=7.6, color="#333333", linespacing=1.5)
        ax.text(x0 + box_w / 2, 1.05, f"RAN\n{subtitle}", ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=color, linespacing=1.4)

        if i < n - 1:
            arrow = FancyArrowPatch(
                (x0 + box_w + 0.05, 5.0), (x0 + box_w + 0.55, 5.0),
                arrowstyle="-|>", mutation_scale=20, linewidth=2, color="#666666",
            )
            ax.add_patch(arrow)

    ax.text(
        0.3, 9.85,
        "TEMPO -> AirNow NO2: predictor tiers used in the ablation grid",
        fontsize=15, fontweight="bold", ha="left", va="top",
    )
    fig.text(
        0.5, 0.01,
        "Each tier is a prefix of config.ACTIVE_PREDICTORS, trained for both gnn_transformer and gnn_mamba\n"
        "through the same production pipeline (train_ablation_grid.py). See outputs/ablation_grid/ for per-tier results.",
        ha="center", va="bottom", fontsize=8, color="#555555", style="italic",
    )

    out_path = ROOT / "outputs" / "figures" / "predictor_tiers.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
