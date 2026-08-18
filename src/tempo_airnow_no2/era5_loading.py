"""ERA5 meteorology extraction at AirNow station locations.

Source: genuine ERA5 reanalysis data found in another project on this shared
filesystem (/mnt/data3/veasl001/TEMPO_Replication/data), used here read-only.
Two distinct source layouts with different spatial coverage:

1. data/raw/era5_d2m_tcc_west.nc -- 2m dewpoint (d2m) + total cloud cover (tcc),
   hourly, 2023-07-01 to 2024-09-30, lat 30-53 / lon -130 to -99. Covers all
   197 AirNow stations used by this project.

2. data/raw/ecmwf/era5_california_YYYY_MM.nc -- 10m wind (u10, v10), 2m temp
   (t2m), and boundary layer height (blh), hourly, 2023-08 to 2024-09, native
   ~0.25deg resolution, but the grid itself only spans California
   (32.5-42.5N / -124.5 to -114.0W, confirmed from the source project's own
   CDS API request). Only stations physically inside that box get real
   values; everything else is left NaN rather than incorrectly snapped to
   the nearest edge grid cell.

(Their regridded 1x1km CA product also has these fields but is far too slow
to point-query -- 60s+ per variable per month -- since upsampling to 1km from
native ~25km resolution doesn't add real information, only redundant grid
points. The native-resolution ecmwf/ files are used instead.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data_loading import _discover_files

DEFAULT_TIME_COL = "timestamp"


def extract_era5_broad_at_stations(
    d2m_tcc_path: str | Path,
    stations_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract d2m + tcc at station locations from the full-coverage merged file."""
    import netCDF4 as nc4

    station_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    station_lons = stations_df["longitude"].to_numpy(dtype=np.float64)

    with nc4.Dataset(str(d2m_tcc_path)) as ds:
        grid_lats = np.array(ds.variables["lat"][:], dtype=np.float64)
        grid_lons = np.array(ds.variables["lon"][:], dtype=np.float64)
        times = pd.to_datetime(ds.variables["time"][:], unit="s", utc=True)
        d2m = np.ma.filled(ds.variables["d2m"][:], np.nan)  # (time, lat, lon)
        tcc = np.ma.filled(ds.variables["tcc"][:], np.nan)

    lat_idx = np.argmin(np.abs(grid_lats[:, None] - station_lats[None, :]), axis=0)
    lon_idx = np.argmin(np.abs(grid_lons[:, None] - station_lons[None, :]), axis=0)

    d2m_vals = d2m[:, lat_idx, lon_idx]  # (time, n_stations)
    tcc_vals = tcc[:, lat_idx, lon_idx]

    n_times, n_stations = len(times), len(station_lats)
    return pd.DataFrame({
        DEFAULT_TIME_COL: np.repeat(times, n_stations),
        "latitude": np.tile(station_lats, n_times),
        "longitude": np.tile(station_lons, n_times),
        "d2m": d2m_vals.ravel(),
        "tcc": tcc_vals.ravel(),
    })


def extract_era5_ca_at_stations(
    ecmwf_root: str | Path,
    stations_df: pd.DataFrame,
    date_start: str | None = None,
    date_end: str | None = None,
) -> pd.DataFrame:
    """Extract u10/v10/t2m/blh at station locations from the CA-only monthly files.

    Stations outside the CA grid's bounding box are dropped (not snapped to
    the nearest edge cell) -- their rows simply never appear here, so the
    downstream merge leaves them NaN.
    """
    import netCDF4 as nc4

    files = _discover_files(ecmwf_root, ["*.nc"])
    files = [f for f in files if "test_era5" not in f.name]
    if not files:
        raise ValueError(f"No ERA5 California files found under: {ecmwf_root}")
    # Monthly files (~15 total) -- cheap enough to just read all of them rather
    # than try to reconcile month-granularity filenames against exact date_start/
    # date_end instants; anything outside the real data range is discarded by
    # the downstream merge_asof anyway.

    with nc4.Dataset(str(files[0])) as ds:
        grid_lats = np.array(ds.variables["latitude"][:], dtype=np.float64)
        grid_lons = np.array(ds.variables["longitude"][:], dtype=np.float64)

    in_domain = (
        (stations_df["latitude"] >= grid_lats.min()) & (stations_df["latitude"] <= grid_lats.max())
        & (stations_df["longitude"] >= grid_lons.min()) & (stations_df["longitude"] <= grid_lons.max())
    )
    ca_stations = stations_df.loc[in_domain].reset_index(drop=True)
    if ca_stations.empty:
        return pd.DataFrame(columns=[DEFAULT_TIME_COL, "latitude", "longitude", "u10", "v10", "t2m", "blh"])

    station_lats = ca_stations["latitude"].to_numpy(dtype=np.float64)
    station_lons = ca_stations["longitude"].to_numpy(dtype=np.float64)
    lat_idx = np.argmin(np.abs(grid_lats[:, None] - station_lats[None, :]), axis=0)
    lon_idx = np.argmin(np.abs(grid_lons[:, None] - station_lons[None, :]), axis=0)

    parts = []
    n = len(files)
    for i, path in enumerate(files):
        print(f"  ERA5-CA {i+1}/{n} ...", flush=True)
        chunk = _read_era5_ca_at_indices(path, lat_idx, lon_idx, station_lats, station_lons)
        if chunk is not None and not chunk.empty:
            parts.append(chunk)

    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=[DEFAULT_TIME_COL, "latitude", "longitude", "u10", "v10", "t2m", "blh"])
    )


def _read_era5_ca_at_indices(
    path: Path,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    station_lats: np.ndarray,
    station_lons: np.ndarray,
) -> pd.DataFrame | None:
    import netCDF4 as nc4

    try:
        with nc4.Dataset(str(path)) as ds:
            times = pd.to_datetime(ds.variables["valid_time"][:], unit="s", utc=True)
            u10 = np.ma.filled(ds.variables["u10"][:], np.nan)
            v10 = np.ma.filled(ds.variables["v10"][:], np.nan)
            t2m = np.ma.filled(ds.variables["t2m"][:], np.nan)
            blh = np.ma.filled(ds.variables["blh"][:], np.nan)

        n_times, n_stations = len(times), len(station_lats)
        return pd.DataFrame({
            DEFAULT_TIME_COL: np.repeat(times, n_stations),
            "latitude": np.tile(station_lats, n_times),
            "longitude": np.tile(station_lons, n_times),
            "u10": u10[:, lat_idx, lon_idx].ravel(),
            "v10": v10[:, lat_idx, lon_idx].ravel(),
            "t2m": t2m[:, lat_idx, lon_idx].ravel(),
            "blh": blh[:, lat_idx, lon_idx].ravel(),
        })
    except Exception:
        return None
