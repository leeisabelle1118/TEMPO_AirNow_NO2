from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline


DEFAULT_TARGET_COL = "airnow_no2"
NON_FEATURE_COLS = {"timestamp", "station_id"}


def prepare_baseline_xy(
    df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare numeric features/target from modeling dataframe.

    Works with the loader output schema where target is `airnow_no2` and
    non-feature columns can include timestamp/location metadata.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing from dataframe.")

    feature_df = df.drop(columns=[target_col], errors="ignore").copy()
    for col in NON_FEATURE_COLS:
        if col in feature_df.columns:
            feature_df = feature_df.drop(columns=[col])

    x = feature_df.select_dtypes(include=["number"]).copy()
    if x.empty:
        raise ValueError("No numeric feature columns found for baseline model.")

    y = pd.to_numeric(df[target_col], errors="coerce")
    valid = y.notna()
    if not valid.any():
        raise ValueError("Target column has no valid numeric values.")

    return x.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)


def build_baseline_model() -> Pipeline:
    """Return a lightweight linear baseline robust to missing numeric values."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", LinearRegression()),
        ]
    )


def fit_baseline_from_dataframe(
    df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COL,
) -> tuple[Pipeline, list[str]]:
    """Fit baseline directly from a modeling dataframe and return feature names."""
    x, y = prepare_baseline_xy(df=df, target_col=target_col)
    model = build_baseline_model()
    model.fit(x, y)
    return model, list(x.columns)
