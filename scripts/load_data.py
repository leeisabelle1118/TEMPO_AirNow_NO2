#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.data_loading import build_real_modeling_dataframe
from tempo_airnow_no2.splits import STRICT_SPLIT_WINDOWS


def main() -> None:
    parser = ArgumentParser(
        description="Build aligned TEMPO-AirNow modeling dataframe from real nc/nc4 files."
    )
    parser.add_argument(
        "--tempo-root",
        default=str(ROOT / "data/raw/TEMPO_NO2_L3_V03"),
        help="Path to TEMPO NO2_L3_V03 directory",
    )
    parser.add_argument(
        "--airnow-root",
        default=str(ROOT / "data/raw/AirNow"),
        help="Path to AirNow directory",
    )
    parser.add_argument(
        "--output-csv",
        default=str(ROOT / "data/processed/modeling_dataframe.csv"),
        help="Output path for aligned modeling dataframe",
    )
    parser.add_argument(
        "--time-tolerance",
        default="2H",
        help="Max time gap for TEMPO→AirNow alignment (e.g. 2H, 30min)",
    )
    parser.add_argument(
        "--no-spike-features",
        action="store_true",
        help="Disable lag/rolling spike-sensitive features",
    )
    # Default date range covers the full strict split window
    parser.add_argument(
        "--date-start",
        default=STRICT_SPLIT_WINDOWS["train"][0],
        help="Earliest date to load (YYYY-MM-DD, inclusive)",
    )
    parser.add_argument(
        "--date-end",
        default=STRICT_SPLIT_WINDOWS["test"][1],
        help="Latest date to load (YYYY-MM-DD, inclusive)",
    )
    args = parser.parse_args()

    modeling_df = build_real_modeling_dataframe(
        tempo_root=args.tempo_root,
        airnow_root=args.airnow_root,
        output_csv=args.output_csv,
        time_tolerance=args.time_tolerance,
        include_spike_features=not args.no_spike_features,
        date_start=args.date_start,
        date_end=args.date_end,
    )

    ts = modeling_df["timestamp"].agg(["min", "max"])
    print(f"\nRows    : {len(modeling_df):,}")
    print(f"Columns : {', '.join(modeling_df.columns)}")
    print(f"Date range: {ts['min']}  →  {ts['max']}")
    print(f"Wrote   : {args.output_csv}")


if __name__ == "__main__":
    main()
