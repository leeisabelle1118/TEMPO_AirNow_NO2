"""Shared configuration: predictor schema used by all model families.

Features are engineered from modeling_dataframe.csv columns.  Cyclical encodings
(hour_sin/cos, day_of_week_sin) are derived in training.py before model fitting.
"""
import numpy as np

ACTIVE_PREDICTORS: list[str] = [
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
    "sp",
    "u_1000hpa",
    "v_1000hpa",
    "t_1000hpa",
    "d2m",
    "tcc",
    "u10",
    "v10",
    "t2m",
    "blh",
    "road_density",
    "traffic_aadt",
]


def engineer_cyclical_features(df):
    """Add sin/cos cyclical encodings derived from raw hour/weekday columns."""
    import pandas as pd
    df = df.copy()
    if "hour_of_day" in df.columns:
        df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    if "day_of_week" in df.columns:
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df
