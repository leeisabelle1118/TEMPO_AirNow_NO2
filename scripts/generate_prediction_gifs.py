#!/usr/bin/env python3
"""Build the two prediction GIFs from a saved predictions.parquet.

Source run: tier2_core15_1h (full 15-predictor set, genuine 1-hour-ahead
forecast) -- the most complete model among the ones actually trained.

Both GIFs are station-location scatter maps on a Cartopy basemap (coastline,
state/country borders), Predicted | Actual side by side, sharing one fixed
color scale so frames are comparable. Missing station coverage in a given
frame is left absent (not interpolated), per the project's existing
convention of keeping data gaps explicit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tempo_plots import _add_basemap  # noqa: E402

SOURCE_RUN = "tier2_core15_1h"
CMAP = "viridis"


def _frame_scatter(ax, sub: pd.DataFrame, col: str, title: str, vmin: float, vmax: float, extent: tuple):
    _add_basemap(ax, extent, highways=False)
    sc = ax.scatter(
        sub["longitude"], sub["latitude"], c=sub[col], cmap=CMAP,
        vmin=vmin, vmax=vmax, s=45, edgecolors="black", linewidths=0.3,
        transform=ccrs.PlateCarree(), zorder=4,
    )
    ax.set_title(title, fontsize=11)
    return sc


def build_test_period_gif(df: pd.DataFrame, out_path: Path, sample_hour: int = 18) -> None:
    """One frame per day of the test period, sampled at a fixed UTC hour."""
    daily = df[df["timestamp"].dt.hour == sample_hour].copy()
    if daily.empty:
        # fall back to whichever hour has the most coverage
        sample_hour = df["timestamp"].dt.hour.value_counts().idxmax()
        daily = df[df["timestamp"].dt.hour == sample_hour].copy()

    dates = sorted(daily["timestamp"].dt.date.unique())
    vmin, vmax = df["y_true"].quantile(0.02), df["y_true"].quantile(0.98)
    extent = (
        df["longitude"].min() - 0.3, df["longitude"].max() + 0.3,
        df["latitude"].min() - 0.3, df["latitude"].max() + 0.3,
    )

    frames = []
    for date in dates:
        sub = daily[daily["timestamp"].dt.date == date]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), subplot_kw={"projection": ccrs.PlateCarree()})
        _frame_scatter(axes[0], sub, "y_pred", "Predicted (1h ahead)", vmin, vmax, extent)
        sc = _frame_scatter(axes[1], sub, "y_true", "Actual AirNow NO2", vmin, vmax, extent)
        fig.suptitle(f"{date}  {sample_hour:02d}:00 UTC  (n={len(sub)} stations)", fontsize=12, fontweight="bold")
        fig.colorbar(sc, ax=axes, shrink=0.8, label="NO2 (ppb)")
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(frame)
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, duration=0.35, loop=0)
    print(f"Saved {out_path} ({len(frames)} frames, sampled at {sample_hour:02d}:00 UTC)")


def build_one_day_gif(df: pd.DataFrame, out_path: Path) -> None:
    """24 hourly frames for the day with the best station coverage in the test set."""
    coverage = df.groupby(df["timestamp"].dt.date)["station_id"].nunique()
    best_day = coverage.idxmax()
    day_df = df[df["timestamp"].dt.date == best_day]

    vmin, vmax = day_df["y_true"].quantile(0.02), day_df["y_true"].quantile(0.98)
    extent = (
        df["longitude"].min() - 0.3, df["longitude"].max() + 0.3,
        df["latitude"].min() - 0.3, df["latitude"].max() + 0.3,
    )

    frames = []
    for hour in range(24):
        sub = day_df[day_df["timestamp"].dt.hour == hour]
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), subplot_kw={"projection": ccrs.PlateCarree()})
        if sub.empty:
            for ax, t in zip(axes, ["Predicted (1h ahead)", "Actual AirNow NO2"]):
                _add_basemap(ax, extent, highways=False)
                ax.set_title(t, fontsize=11)
                ax.text(0.5, 0.5, "no coverage this hour", ha="center", va="center", transform=ax.transAxes, color="gray")
            sc = None
        else:
            _frame_scatter(axes[0], sub, "y_pred", "Predicted (1h ahead)", vmin, vmax, extent)
            sc = _frame_scatter(axes[1], sub, "y_true", "Actual AirNow NO2", vmin, vmax, extent)
        fig.suptitle(f"{best_day}  {hour:02d}:00 UTC  (n={len(sub)} stations)", fontsize=12, fontweight="bold")
        if sc is not None:
            fig.colorbar(sc, ax=axes, shrink=0.8, label="NO2 (ppb)")
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(frame)
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, duration=0.4, loop=0)
    print(f"Saved {out_path} (day={best_day}, {len(frames)} frames, {day_df['station_id'].nunique()} stations covered)")


def main() -> None:
    pred_path = ROOT / "outputs" / "runs" / SOURCE_RUN / "predictions.parquet"
    df = pd.read_parquet(pred_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    build_test_period_gif(df, ROOT / "outputs" / "figures" / "airnow_1hr_predictions.gif")
    build_one_day_gif(df, ROOT / "outputs" / "figures" / "one_day_pred_vs_actual.gif")


if __name__ == "__main__":
    main()
