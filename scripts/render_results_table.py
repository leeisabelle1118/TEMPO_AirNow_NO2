#!/usr/bin/env python3
"""Render outputs/results/results_table.csv as a PNG table image."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    csv_path = ROOT / "outputs" / "results" / "results_table.csv"
    df = pd.read_csv(csv_path)
    df = df.sort_values(["tier", "target"]).reset_index(drop=True)

    display_cols = ["tier_name", "target", "r2", "rmse", "mae", "n_test", "train_seconds", "best_epoch", "notes"]
    display = df[display_cols].copy()
    display.columns = ["Tier", "Target", "R2", "RMSE", "MAE", "n_test", "Train (s)", "Best Epoch", "Notes"]
    for col in ["R2", "RMSE", "MAE"]:
        display[col] = display[col].map(lambda v: f"{v:.4f}")

    fig, ax = plt.subplots(figsize=(13, 0.6 + 0.5 * len(display)))
    ax.axis("off")
    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.8)
    table.auto_set_column_width(col=list(range(len(display.columns))))

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2f4f6f")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f5f7fa" if row % 2 == 0 else "white")

    ax.set_title("TEMPO -> AirNow NO2 ablation results (test set)", fontsize=13, fontweight="bold", pad=14)

    out_path = ROOT / "outputs" / "results" / "results_table.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
