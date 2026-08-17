"""Per-station TEMPO+calendar ARIMAX baseline.

Separate from the GNN model families (src/tempo_airnow_no2/model_families.py):
no spatial graph -- just the station's own airnow_no2 history plus a small
set of exogenous regressors (tempo_no2 and the raw calendar columns already
in modeling_dataframe.csv), one SARIMAX(order) fit per station.

Validation is forecast directly off the train fit. Test is forecast after
extending the fitted model with the real validation observations (an
expanding-window continuation via `results.append(..., refit=False)`), so
test predictions aren't compounding validation-period forecast error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

DEFAULT_ORDER: tuple[int, int, int] = (2, 1, 1)
DEFAULT_MIN_TRAIN_OBS = 50
DEFAULT_MAXITER = 200

# tempo_no2 (satellite NO2 column) plus the raw calendar columns already in
# modeling_dataframe.csv. Deliberately excludes latitude/longitude (constant
# within a single station's series, so unusable as exog there) and the
# tempo_no2_lag_*/roll_*/delta_prev columns (redundant with ARIMA's own AR
# terms on the same series).
DEFAULT_EXOG_COLS: tuple[str, ...] = (
    "tempo_no2",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "month",
    "season",
    "doy_sin",
    "doy_cos",
)


@dataclass
class StationSeries:
    station_id: str
    latitude: float
    longitude: float
    train: pd.DataFrame       # columns: [timestamp_col, target_col, *exog_cols], sorted, no NaNs
    validation: pd.DataFrame
    test: pd.DataFrame


def build_station_series(
    split: dict[str, pd.DataFrame],
    station_col: str,
    timestamp_col: str,
    target_col: str,
    exog_cols: list[str],
    min_train_obs: int = DEFAULT_MIN_TRAIN_OBS,
) -> list[StationSeries]:
    """Group each chronological split by station, keeping stations with
    enough train coverage and at least one validation or test row."""

    numeric_cols = [target_col] + list(exog_cols)

    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        out = df[[timestamp_col] + numeric_cols].copy()
        for col in numeric_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        return out.dropna().sort_values(timestamp_col).reset_index(drop=True)

    train_df, val_df, test_df = split["train"], split["validation"], split["test"]
    coords = (
        pd.concat([train_df, val_df, test_df])[[station_col, "latitude", "longitude"]]
        .groupby(station_col)
        .mean()
    )

    stations: list[StationSeries] = []
    for station_id, coord in coords.iterrows():
        train_s = _prep(train_df[train_df[station_col] == station_id])
        if len(train_s) < min_train_obs:
            continue
        val_s = _prep(val_df[val_df[station_col] == station_id])
        test_s = _prep(test_df[test_df[station_col] == station_id])
        if val_s.empty and test_s.empty:
            continue
        stations.append(
            StationSeries(
                station_id=station_id,
                latitude=float(coord["latitude"]),
                longitude=float(coord["longitude"]),
                train=train_s,
                validation=val_s,
                test=test_s,
            )
        )
    return stations


def fit_and_forecast_station(
    series: StationSeries,
    target_col: str,
    exog_cols: list[str],
    order: tuple[int, int, int] = DEFAULT_ORDER,
    maxiter: int = DEFAULT_MAXITER,
):
    """Fit on train, then produce rolling one-step-ahead predictions for
    validation and test (each step's forecast conditions on the true prior
    observation, via `results.apply(...).fittedvalues` -- not a single blind
    multi-hundred-step forecast from the train cutoff).

    A blind `get_forecast(steps=len(validation))` was tried first and
    diverges badly once more than one exog column is used: with d=1
    differencing the exog "mean" term isn't itself differenced, so any
    regressor whose effect is imperfectly identified compounds through the
    unit root over a 300-900 step blind horizon (confirmed: one station's
    test R^2 went from -67 blind to +0.49 rolling one-step). Rolling
    one-step-ahead is also the standard way ARIMA forecast accuracy is
    evaluated, and realistic for an air-quality nowcasting deployment where
    each hour's true reading is available before predicting the next.

    validation is scored against `results` (train-only fit); test is scored
    after extending the fitted state with the true validation observations
    (`results.append(..., refit=False)`), so test isn't left cold-started
    from a month-stale train cutoff.

    Returns (final_results, exog_mean, exog_std, val_out, test_out) where
    val_out/test_out are the input frames plus a `y_pred` column, and
    exog_mean/exog_std are the train-only per-column standardization stats
    (arrays of shape (len(exog_cols),)) needed to reuse final_results for any
    future out-of-sample forecast."""
    # tempo_no2 is raw molecules/cm^2 (~1e15-1e16) while the calendar columns
    # are O(1)-O(30); left unscaled, SARIMAX's exog coefficient estimates are
    # numerically unstable and forecasts blow up. Standardize every exog
    # column using train-only stats -- endog (the target) stays in its
    # native ppb scale.
    train_exog = series.train[exog_cols].to_numpy(dtype=np.float64)
    exog_mean = train_exog.mean(axis=0)
    exog_std = train_exog.std(axis=0)
    exog_std = np.where(exog_std < 1e-8, 1.0, exog_std)

    def _scale(df: pd.DataFrame) -> np.ndarray:
        return (df[exog_cols].to_numpy(dtype=np.float64) - exog_mean) / exog_std

    model = SARIMAX(
        endog=series.train[target_col].to_numpy(),
        exog=_scale(series.train),
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    # More exog columns (8, up from tempo_no2 alone) means more free
    # parameters to optimize; the statsmodels default maxiter=50 leaves the
    # multivariate fit under-converged (ConvergenceWarning, unstable exog
    # coefficients), so it needs a larger iteration budget.
    results = model.fit(disp=False, maxiter=maxiter)

    val_out = series.validation.copy()
    if not val_out.empty:
        val_applied = results.apply(
            endog=series.validation[target_col].to_numpy(), exog=_scale(series.validation)
        )
        val_out["y_pred"] = np.asarray(val_applied.fittedvalues)

    final_results = results
    if not series.validation.empty:
        final_results = results.append(
            endog=series.validation[target_col].to_numpy(),
            exog=_scale(series.validation),
            refit=False,
        )

    test_out = series.test.copy()
    if not test_out.empty:
        test_applied = final_results.apply(
            endog=series.test[target_col].to_numpy(), exog=_scale(series.test)
        )
        test_out["y_pred"] = np.asarray(test_applied.fittedvalues)

    return final_results, exog_mean, exog_std, val_out, test_out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2,
    }
