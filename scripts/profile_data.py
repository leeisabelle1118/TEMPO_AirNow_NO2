#!/usr/bin/env python3
"""Quick data profile for the TEMPO-to-AirNow modeling dataframe."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NUMERIC_COLS = [
    "tempo_no2", "airnow_no2",
    "hour_of_day", "day_of_week", "month", "season",
    "doy_sin", "doy_cos",
    "tempo_no2_lag_1", "tempo_no2_lag_3",
    "tempo_no2_roll_mean_3", "tempo_no2_roll_std_3", "tempo_no2_delta_prev",
]

# Thresholds based on physical plausibility
SPIKE_THRESHOLDS = {
    "airnow_no2":  {"low": 0.0,  "high": 500.0},   # ppb
    "tempo_no2":   {"low": 0.0,  "high": 1e17},     # molecules/cm²; realistic max ~5e16
}
SPIKE_QUANTILE = 0.999


def main() -> None:
    parser = ArgumentParser(description="Profile the TEMPO-AirNow modeling dataframe.")
    parser.add_argument(
        "--dataset-csv",
        default=str(ROOT / "data/processed/modeling_dataframe.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "outputs/data_profile.json"),
    )
    args = parser.parse_args()

    print(f"Loading {args.dataset_csv} ...")
    df = pd.read_csv(args.dataset_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    print(f"  {len(df):,} rows  ×  {df.shape[1]} columns")

    report = {}

    # ── overview ──────────────────────────────────────────────────────────
    report["overview"] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "date_start": str(df["timestamp"].min()),
        "date_end":   str(df["timestamp"].max()),
        "stations": int(df[["latitude", "longitude"]].drop_duplicates().shape[0]),
    }

    # ── missing values ─────────────────────────────────────────────────────
    missing = df.isnull().sum()
    report["missing"] = {
        col: {"count": int(n), "pct": round(100 * n / len(df), 3)}
        for col, n in missing.items()
        if n > 0
    }
    print(f"\nMissing value columns: {len(report['missing'])}")
    for col, info in report["missing"].items():
        print(f"  {col:35s}  {info['count']:>8,}  ({info['pct']:.2f}%)")

    # ── numeric summary stats ──────────────────────────────────────────────
    present_num = [c for c in NUMERIC_COLS if c in df.columns]
    stats = {}
    for col in present_num:
        s = df[col].dropna()
        stats[col] = {
            "count":  int(s.count()),
            "mean":   _f(s.mean()),
            "std":    _f(s.std()),
            "min":    _f(s.min()),
            "p01":    _f(s.quantile(0.01)),
            "p25":    _f(s.quantile(0.25)),
            "p50":    _f(s.quantile(0.50)),
            "p75":    _f(s.quantile(0.75)),
            "p99":    _f(s.quantile(0.99)),
            "p999":   _f(s.quantile(0.999)),
            "max":    _f(s.max()),
        }
    report["numeric_stats"] = stats
    print(f"\nNumeric summary ({len(present_num)} columns):")
    for col, st in stats.items():
        print(f"  {col:35s}  mean={st['mean']:.4g}  p99={st['p99']:.4g}  max={st['max']:.4g}")

    # ── spike / anomaly flags ──────────────────────────────────────────────
    spikes = {}
    for col, bounds in SPIKE_THRESHOLDS.items():
        if col not in df.columns:
            continue
        below = int((df[col] < bounds["low"]).sum())
        above = int((df[col] > bounds["high"]).sum())
        q999  = float(df[col].quantile(SPIKE_QUANTILE))
        spikes[col] = {
            "below_physical_min": below,
            "above_physical_max": above,
            "p999": _f(q999),
            "physical_min": bounds["low"],
            "physical_max": bounds["high"],
        }
    # flag any column whose p999 > 10× median as a generic spike indicator
    for col in ["airnow_no2", "tempo_no2", "tempo_no2_delta_prev"]:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        median = s.median()
        p999   = s.quantile(0.999)
        if median > 0 and p999 > 10 * median:
            spikes.setdefault(col, {})["spike_flag"] = (
                f"p999 ({p999:.3g}) > 10× median ({median:.3g})"
            )
    report["spikes"] = spikes
    print("\nSpike / anomaly flags:")
    for col, info in spikes.items():
        print(f"  {col}:")
        for k, v in info.items():
            print(f"    {k}: {v}")

    # ── per-station row counts (top 10 and bottom 10) ─────────────────────
    station_counts = (
        df.groupby(["latitude", "longitude"])
        .size()
        .reset_index(name="row_count")
        .sort_values("row_count", ascending=False)
    )
    report["station_coverage"] = {
        "total_stations": int(len(station_counts)),
        "min_rows":       int(station_counts["row_count"].min()),
        "max_rows":       int(station_counts["row_count"].max()),
        "mean_rows":      round(float(station_counts["row_count"].mean()), 1),
        "bottom_10": station_counts.tail(10)[
            ["latitude", "longitude", "row_count"]
        ].to_dict("records"),
    }
    print(f"\nStations: {len(station_counts)}  "
          f"rows/station: min={report['station_coverage']['min_rows']}  "
          f"mean={report['station_coverage']['mean_rows']:.0f}  "
          f"max={report['station_coverage']['max_rows']}")

    # ── monthly row counts ─────────────────────────────────────────────────
    monthly = (
        df.groupby(df["timestamp"].dt.to_period("M").astype(str))
        .size()
        .to_dict()
    )
    report["monthly_counts"] = {str(k): int(v) for k, v in sorted(monthly.items())}
    print("\nMonthly row counts:")
    for month, count in report["monthly_counts"].items():
        print(f"  {month}  {count:>8,}")

    # ── write report ──────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nProfile saved to: {out_path}")


def _f(v) -> float:
    """Convert numpy scalar to a plain float, preserving nan/inf as string."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(v)


if __name__ == "__main__":
    main()
