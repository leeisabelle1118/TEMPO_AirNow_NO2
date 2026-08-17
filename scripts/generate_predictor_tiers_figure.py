#!/usr/bin/env python3
"""Static predictor-tiers diagram for the ablation deliverables. No training
required -- built directly from the tier predictor lists in train_ablation.py.

Tier 3 is drawn but marked NOT RUN: it needs ERA5 meteorology, traffic
proximity, and static geographic data that don't exist in this repo and would
require external credentials/sourcing decisions -- see train_ablation.py's
module docstring and the conversation this was scoped from.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_ablation import TIER1_PREDICTORS, TIER2_PREDICTORS  # noqa: E402

TIER3_PREDICTORS_PLANNED = [
    "blh", "u10", "v10", "t2m", "d2m", "sp", "tcc",
    "thermal_inversion_proxy", "solar_zenith_angle",
    "traffic_proximity_index", "distance_to_major_road_km",
    "population", "elevation", "distance_to_coast_km",
]

TIERS = [
    ("Tier 1\nbaseline_target_only", TIER1_PREDICTORS, "#5b8def", True,
     "Sanity floor: raw TEMPO pixel only"),
    ("Tier 2\ncore_15", TIER2_PREDICTORS, "#2f9e6f", True,
     "TEMPO (+lags/rolling) + calendar + lat/lon"),
    ("Tier 3\nfull_predictors", TIER3_PREDICTORS_PLANNED, "#c9642c", False,
     "NOT RUN -- needs ERA5/traffic/geo data\nnot present in this repo"),
]


def wrap_list(items: list[str], width: int = 26) -> str:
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
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 3 * 4.6)
    ax.set_ylim(0, 10)
    ax.axis("off")

    box_w, box_h = 4.0, 8.6
    for i, (title, predictors, color, ran, subtitle) in enumerate(TIERS):
        x0 = i * 4.6 + 0.3
        alpha = 1.0 if ran else 0.35
        box = FancyBboxPatch(
            (x0, 0.6), box_w, box_h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.5, edgecolor=color, facecolor=color,
            alpha=0.12 if ran else 0.06,
        )
        ax.add_patch(box)
        header = FancyBboxPatch(
            (x0, 8.0), box_w, 1.2,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=0, facecolor=color, alpha=alpha,
        )
        ax.add_patch(header)
        ax.text(x0 + box_w / 2, 8.6, title, ha="center", va="center",
                fontsize=13, fontweight="bold", color="white")
        ax.text(x0 + box_w / 2, 7.55, f"n = {len(predictors)} predictor(s)",
                ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=color if ran else "#999999")
        ax.text(x0 + box_w / 2, 4.6, wrap_list(predictors), ha="center", va="center",
                fontsize=8.3, color="#333333" if ran else "#888888", linespacing=1.6)
        status = "RAN" if ran else "NOT RUN"
        ax.text(x0 + box_w / 2, 1.05, f"{status}\n{subtitle}", ha="center", va="center",
                fontsize=8.5, fontweight="bold" if ran else "normal",
                color=color if ran else "#c0392b", linespacing=1.4)

        if i < len(TIERS) - 1:
            arrow = FancyArrowPatch(
                (x0 + box_w + 0.05, 5.0), (x0 + box_w + 0.45, 5.0),
                arrowstyle="-|>", mutation_scale=20, linewidth=2, color="#666666",
            )
            ax.add_patch(arrow)

    ax.text(
        0.3, 9.85,
        "TEMPO -> AirNow NO2: predictor tiers used in the ablation",
        fontsize=15, fontweight="bold", ha="left", va="top",
    )
    ax.text(
        0.3, 9.5,
        "Same architecture (GNN-Mamba Temporal) and hyperparameters across tiers -- only the feature set changes.",
        fontsize=9.5, color="#555555", ha="left", va="top",
    )
    fig.text(
        0.5, 0.01,
        "Daily-target fix: hour_of_day is dropped from Tier 2's 15 predictors for the daily target only (it's a\n"
        "constant 0 there -- resample_to_daily() floors timestamps to midnight). Training runs are now seeded for\n"
        "reproducibility. See outputs/diagnostics/daily_tier2_audit.json and outputs/results/results_table.csv.",
        ha="center", va="bottom", fontsize=8, color="#555555", style="italic",
    )

    out_path = ROOT / "outputs" / "figures" / "predictor_tiers.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
