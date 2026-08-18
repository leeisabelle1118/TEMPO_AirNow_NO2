"""MERRA-2 meteorology extraction at AirNow station locations.

Source: MERRA-2 M2I3NPASM ("inst3_3d_asm_Np"), a 3-hourly *pressure-level*
assimilated-state product (data/raw/MERRA2 -> /mnt/data3/MERRA2/daily_subset).
This is not the surface/single-level collection ERA5's blh/u10/v10/t2m/tcc
come from -- boundary layer height (PBLH) and true 10m/2m diagnostics are not
present anywhere in this MERRA-2 download (they live in the separate
M2T1NXFLX/M2T1NXSLV/M2T1NXRAD collections, which were never downloaded).

What's genuinely available and extracted here:
- sp: surface pressure (PS), a real surface-level field.
- u_1000hpa, v_1000hpa, t_1000hpa: horizontal wind and temperature at the
  1000 hPa pressure level (the lowest level in the file) -- a proxy for
  near-surface conditions, NOT the same physical quantity as ERA5's
  u10/v10/t2m (which are boundary-layer-diagnostic 10m/2m values). Named
  distinctly to avoid mislabeling. At high-elevation stations 1000 hPa can
  sit below actual ground level, in which case the source data is masked and
  these come back as NaN -- left for the existing pipeline imputer to handle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data_loading import _discover_files, _filter_files_by_date

DEFAULT_TIME_COL = "timestamp"
SURFACE_LEVEL_HPA = 1000.0


def extract_merra2_at_stations(
    meteo_root: str | Path,
    stations_df: pd.DataFrame,
    date_start: str | None = None,
    date_end: str | None = None,
) -> pd.DataFrame:
    """Extract MERRA-2 surface pressure + 1000 hPa wind/temperature at station locations.

    Mirrors data_loading.extract_tempo_at_stations: precomputes the nearest
    MERRA-2 grid index per station once, then applies it to every daily file,
    so memory stays bounded to one day's (43 x 45) grid at a time rather than
    the full multi-year cube.
    """
    import netCDF4 as nc4

    files = _discover_files(meteo_root, ["*.nc4", "*.nc"])
    if not files:
        raise ValueError(f"No MERRA-2 files found under: {meteo_root}")
    if date_start or date_end:
        files = _filter_files_by_date(files, r"_(\d{8})\.nc4$", "%Y%m%d", date_start, date_end)

    station_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    station_lons = stations_df["longitude"].to_numpy(dtype=np.float64)

    with nc4.Dataset(str(files[0])) as ds:
        grid_lats = np.array(ds.variables["lat"][:], dtype=np.float64)
        grid_lons = np.array(ds.variables["lon"][:], dtype=np.float64)
        levels = np.array(ds.variables["lev"][:], dtype=np.float64)
    level_idx = int(np.argmin(np.abs(levels - SURFACE_LEVEL_HPA)))

    # Nearest-neighbour grid index per station (vectorised, computed once).
    lat_idx = np.argmin(np.abs(grid_lats[:, None] - station_lats[None, :]), axis=0)
    lon_idx = np.argmin(np.abs(grid_lons[:, None] - station_lons[None, :]), axis=0)

    parts = []
    n = len(files)
    for i, path in enumerate(files):
        if (i + 1) % 100 == 0 or (i + 1) == n:
            print(f"  MERRA-2 {i+1}/{n} ...", flush=True)
        chunk = _read_merra2_at_indices(
            path, lat_idx, lon_idx, station_lats, station_lons, level_idx
        )
        if chunk is not None and not chunk.empty:
            parts.append(chunk)

    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=[DEFAULT_TIME_COL, "latitude", "longitude", "sp", "u_1000hpa", "v_1000hpa", "t_1000hpa"])
    )


def _read_merra2_at_indices(
    path: Path,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    station_lats: np.ndarray,
    station_lons: np.ndarray,
    level_idx: int,
) -> pd.DataFrame | None:
    """Read one MERRA-2 daily file, extract PS + U/V/T(1000hPa) at station grid indices."""
    import netCDF4 as nc4

    try:
        with nc4.Dataset(str(path)) as ds:
            t_var = ds.variables["time"]
            times = pd.to_datetime(
                [str(x) for x in nc4.num2date(t_var[:], t_var.units)], utc=True
            )
            n_times = len(times)
            n_stations = len(station_lats)

            ps = np.ma.filled(ds.variables["PS"][:], np.nan)  # (time, lat, lon)
            u = np.ma.filled(ds.variables["U"][:, level_idx, :, :], np.nan)
            v = np.ma.filled(ds.variables["V"][:, level_idx, :, :], np.nan)
            t = np.ma.filled(ds.variables["T"][:, level_idx, :, :], np.nan)

        ps_vals = ps[:, lat_idx, lon_idx]  # (time, n_stations)
        u_vals = u[:, lat_idx, lon_idx]
        v_vals = v[:, lat_idx, lon_idx]
        t_vals = t[:, lat_idx, lon_idx]

        df = pd.DataFrame({
            DEFAULT_TIME_COL: np.repeat(times, n_stations),
            "latitude": np.tile(station_lats, n_times),
            "longitude": np.tile(station_lons, n_times),
            "sp": ps_vals.ravel(),
            "u_1000hpa": u_vals.ravel(),
            "v_1000hpa": v_vals.ravel(),
            "t_1000hpa": t_vals.ravel(),
        })
        return df
    except Exception:
        return None


def merge_meteo(
    aligned_df: pd.DataFrame,
    meteo_df: pd.DataFrame,
    timestamp_col: str = DEFAULT_TIME_COL,
    time_tolerance: str = "90min",
    location_decimals: int = 3,
) -> pd.DataFrame:
    """Merge MERRA-2 fields onto an already TEMPO/AirNow-aligned dataframe.

    Nearest-timestamp match per station, same merge_asof pattern as
    data_loading.align_tempo_airnow. MERRA-2 is 3-hourly, so a 90min
    tolerance (half the sampling interval) ensures every row gets its
    genuinely-nearest reading rather than reaching across to a stale one.
    """
    left = aligned_df.copy()
    right = meteo_df.copy()

    left[timestamp_col] = pd.to_datetime(left[timestamp_col], utc=True).astype("datetime64[us, UTC]")
    right[timestamp_col] = pd.to_datetime(right[timestamp_col], utc=True).astype("datetime64[us, UTC]")
    left["lat_key"] = left["latitude"].round(location_decimals)
    left["lon_key"] = left["longitude"].round(location_decimals)
    right["lat_key"] = right["latitude"].round(location_decimals)
    right["lon_key"] = right["longitude"].round(location_decimals)
    right = right.drop(columns=["latitude", "longitude"])

    left = left.sort_values(timestamp_col)
    right = right.sort_values(timestamp_col)

    merged = pd.merge_asof(
        left,
        right,
        on=timestamp_col,
        by=["lat_key", "lon_key"],
        direction="nearest",
        tolerance=pd.Timedelta(time_tolerance),
    )
    return merged.drop(columns=["lat_key", "lon_key"]).reset_index(drop=True)
