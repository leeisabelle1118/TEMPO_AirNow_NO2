"""Run this FIRST, on your own machine, before touching real data.

I wrote gnn_temporal.py / panel_data.py / sequence_dataset.py / train_sequence.py
without being able to execute them (no network/torch in the sandbox that
wrote them), so this generates a tiny synthetic dataset and runs 2 real
epochs end-to-end for both model families to catch shape bugs early.

    python scripts/smoke_test_gnn_temporal.py

Expect ~10-30 seconds on CPU. Any shape mismatch will show up as a stack
trace here rather than 40 minutes into a real training run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tempo_airnow_no2.train_sequence import train_gnn_sequence_model  # noqa: E402


def make_synthetic_df(n_stations: int = 12, n_days: int = 45, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2023-07-01", periods=n_days * 24, freq="1h", tz="UTC")

    station_lats = rng.uniform(33.0, 34.5, size=n_stations)
    station_lons = rng.uniform(-118.5, -117.0, size=n_stations)

    rows = []
    for s in range(n_stations):
        for ts in timestamps:
            hour = ts.hour
            tempo_no2 = max(0.0, 5e15 + 2e15 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 3e14))
            rows.append(
                {
                    "timestamp": ts,
                    "latitude": station_lats[s],
                    "longitude": station_lons[s],
                    "tempo_no2": tempo_no2,
                    "tempo_no2_lag_1": tempo_no2 * 0.98,
                    "tempo_no2_lag_3": tempo_no2 * 0.95,
                    "tempo_no2_roll_mean_3": tempo_no2 * 0.97,
                    "tempo_no2_roll_std_3": abs(rng.normal(1e14, 3e13)),
                    "tempo_no2_delta_prev": rng.normal(0, 2e13),
                    "hour_of_day": hour,
                    "day_of_week": ts.dayofweek,
                    "is_weekend": int(ts.dayofweek >= 5),
                    "month": ts.month,
                    "season": (ts.month % 12) // 3,
                    "doy_sin": np.sin(2 * np.pi * ts.dayofyear / 365),
                    "doy_cos": np.cos(2 * np.pi * ts.dayofyear / 365),
                    "airnow_no2": max(0.0, tempo_no2 / 2e14 + rng.normal(0, 2)),
                }
            )
    return pd.DataFrame(rows)


FEATURE_COLUMNS = [
    "tempo_no2",
    "tempo_no2_lag_1",
    "tempo_no2_lag_3",
    "tempo_no2_roll_mean_3",
    "tempo_no2_roll_std_3",
    "tempo_no2_delta_prev",
    "latitude",
    "longitude",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "month",
    "season",
    "doy_sin",
    "doy_cos",
]


def main() -> None:
    print("Building synthetic dataframe ...")
    df = make_synthetic_df()

    # Reuse the same train/val/test windows train_sequence.py hardcodes, but
    # compressed into the 45-day synthetic range so this actually runs fast.
    import tempo_airnow_no2.train_sequence as ts_module

    ts_module.TRAIN_WINDOW = ("2023-07-01", "2023-08-04")
    ts_module.VAL_WINDOW = ("2023-08-05", "2023-08-09")
    ts_module.TEST_WINDOW = ("2023-08-10", "2023-08-14")

    for family in ts_module.SUPPORTED_SEQUENCE_MODEL_FAMILIES:
        print(f"\n=== smoke-testing {family} ===")
        artifacts = train_gnn_sequence_model(
            df=df,
            model_family=family,
            feature_columns=FEATURE_COLUMNS,
            target_col="airnow_no2",
            timestamp_col="timestamp",
            station_col="station_id",
            model_out=f"/tmp/smoke_{family}.pt",
            artifacts_out=f"/tmp/smoke_{family}_artifacts.json",
            seq_len=24,
            hidden_dim=16,
            batch_size=8,
            max_epochs=2,
            patience=5,
        )
        print(f"{family} OK — val R2={artifacts['metrics']['validation']['r2']:.3f}")

    print("\nAll smoke tests passed — shapes are consistent end-to-end.")


if __name__ == "__main__":
    main()
