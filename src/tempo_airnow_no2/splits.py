from __future__ import annotations

import pandas as pd

STRICT_SPLIT_WINDOWS = {
    "train": ("2023-07-01", "2024-05-31"),
    "validation": ("2024-06-01", "2024-06-30"),
    "test": ("2024-07-01", "2024-09-30"),
}


def split_by_date_ranges(
    modeling_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    windows: dict[str, tuple[str, str]] | None = None,
) -> dict[str, pd.DataFrame | dict[str, dict[str, str]]]:
    """Split modeling dataframe using fixed inclusive date ranges.

    The default ranges enforce a strict chronological split:
    - train: 2023-07-01 to 2024-05-31
    - validation: 2024-06-01 to 2024-06-30
    - test: 2024-07-01 to 2024-09-30
    """
    if timestamp_col not in modeling_df.columns:
        raise ValueError(f"Missing timestamp column: '{timestamp_col}'")

    selected_windows = windows or STRICT_SPLIT_WINDOWS
    _validate_window_order(selected_windows)

    df = modeling_df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    df = df.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)

    parsed = {
        name: (
            pd.Timestamp(start, tz="UTC"),
            pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1),
        )
        for name, (start, end) in selected_windows.items()
    }

    masks = {
        name: (df[timestamp_col] >= start) & (df[timestamp_col] <= end)
        for name, (start, end) in parsed.items()
    }

    train_df = df[masks["train"]].copy()
    val_df = df[masks["validation"]].copy()
    test_df = df[masks["test"]].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "Strict date split produced an empty train/validation/test partition. "
            "Check data coverage against configured date ranges."
        )

    return {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
        "windows": {
            name: {"start": start, "end": end}
            for name, (start, end) in selected_windows.items()
        },
    }


def _validate_window_order(windows: dict[str, tuple[str, str]]) -> None:
    required = ["train", "validation", "test"]
    missing = [name for name in required if name not in windows]
    if missing:
        raise ValueError(f"Split windows missing required keys: {missing}")

    train_start, train_end = windows["train"]
    val_start, val_end = windows["validation"]
    test_start, test_end = windows["test"]

    t0 = pd.Timestamp(train_start)
    t1 = pd.Timestamp(train_end)
    v0 = pd.Timestamp(val_start)
    v1 = pd.Timestamp(val_end)
    s0 = pd.Timestamp(test_start)
    s1 = pd.Timestamp(test_end)

    if not (t0 <= t1 < v0 <= v1 < s0 <= s1):
        raise ValueError("Split windows must be ordered and non-overlapping: train < validation < test.")
