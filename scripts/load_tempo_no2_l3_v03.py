#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tempo_airnow_no2.data_loading import load_tempo_no2_l3_v03


def main() -> None:
    parser = ArgumentParser(
        description="Load TEMPO NO2_L3_V03 observations and extract modeling features."
    )
    parser.add_argument(
        "--tempo-input",
        required=True,
        help="Path to TEMPO file (.csv, .nc, .nc4, .h5, .hdf5)",
    )
    parser.add_argument(
        "--output-csv",
        default=str(ROOT / "data/processed/tempo_no2_l3_features.csv"),
        help="Output path for extracted TEMPO feature table",
    )
    args = parser.parse_args()

    extracted = load_tempo_no2_l3_v03(args.tempo_input, args.output_csv)
    print(f"Extracted rows: {len(extracted)}")
    print(f"Columns: {', '.join(extracted.columns)}")
    print(f"Wrote: {args.output_csv}")


if __name__ == "__main__":
    main()
