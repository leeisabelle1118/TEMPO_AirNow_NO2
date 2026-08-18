"""Road/traffic-density extraction at AirNow station locations.

Two static (non-temporal) covariates, sourced from another project on this
shared filesystem (/mnt/data3/veasl001/TEMPO_Replication), used read-only:

1. road_density -- GRIP4 (Global Roads Inventory Project) total road density
   (m/km^2), read directly from the raw global ESRI-ASCII grid
   (data/raw/grip/grip4_total_dens_m_km2.asc, ~9km cells, worldwide coverage).
   Covers all 197 AirNow stations. The project's own processed version
   (data/processed/grip_road_density_1x1km.nc) is regridded onto their
   California-only 1km grid, which we deliberately bypass here to keep full
   station coverage -- same "go to the native source, not someone else's
   regional crop" pattern used for MERRA-2/ERA5.

2. traffic_aadt -- Caltrans Annual Average Daily Traffic, already rasterized
   to their California-only 1km grid (data/processed/traffic_aadt_1x1km.nc).
   Inherently California-only at the source (Caltrans is CA's DOT); no
   broader-coverage version exists anywhere in that project.

Both are static per-station values (no time dimension), so the merge onto
the modeling dataframe is a plain station-key join, not a nearest-timestamp
merge_asof like the meteorology sources.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def extract_grip_road_density_at_stations(
    grip_asc_path: str | Path,
    stations_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract GRIP4 global road density (m/km^2) at station locations."""
    with open(grip_asc_path) as f:
        header = {}
        for _ in range(6):
            key, val = f.readline().split()
            header[key] = float(val)
        grid = np.loadtxt(f)

    ncols, nrows = int(header["ncols"]), int(header["nrows"])
    xll, yll, cellsize = header["xllcorner"], header["yllcorner"], header["cellsize"]
    nodata = header["NODATA_value"]
    grid = np.where(grid == nodata, np.nan, grid)

    # ESRI ASCII: row 0 = northernmost, row (nrows-1) = southernmost.
    grid_lats = yll + cellsize * (nrows - 0.5 - np.arange(nrows))
    grid_lons = xll + cellsize * (np.arange(ncols) + 0.5)

    station_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    station_lons = stations_df["longitude"].to_numpy(dtype=np.float64)
    lat_idx = np.argmin(np.abs(grid_lats[:, None] - station_lats[None, :]), axis=0)
    lon_idx = np.argmin(np.abs(grid_lons[:, None] - station_lons[None, :]), axis=0)

    return pd.DataFrame({
        "latitude": station_lats,
        "longitude": station_lons,
        "road_density": grid[lat_idx, lon_idx],
    })


def extract_traffic_aadt_at_stations(
    traffic_aadt_nc_path: str | Path,
    stations_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract Caltrans AADT (California only) at station locations."""
    import netCDF4 as nc4

    with nc4.Dataset(str(traffic_aadt_nc_path)) as ds:
        grid_lats = np.array(ds.variables["lat"][:], dtype=np.float64)
        grid_lons = np.array(ds.variables["lon"][:], dtype=np.float64)
        grid = np.ma.filled(ds.variables["traffic_aadt"][:], np.nan)

    in_domain = (
        (stations_df["latitude"] >= grid_lats.min()) & (stations_df["latitude"] <= grid_lats.max())
        & (stations_df["longitude"] >= grid_lons.min()) & (stations_df["longitude"] <= grid_lons.max())
    )
    ca_stations = stations_df.loc[in_domain].reset_index(drop=True)
    if ca_stations.empty:
        return pd.DataFrame(columns=["latitude", "longitude", "traffic_aadt"])

    station_lats = ca_stations["latitude"].to_numpy(dtype=np.float64)
    station_lons = ca_stations["longitude"].to_numpy(dtype=np.float64)
    lat_idx = np.argmin(np.abs(grid_lats[:, None] - station_lats[None, :]), axis=0)
    lon_idx = np.argmin(np.abs(grid_lons[:, None] - station_lons[None, :]), axis=0)

    return pd.DataFrame({
        "latitude": station_lats,
        "longitude": station_lons,
        "traffic_aadt": grid[lat_idx, lon_idx],
    })


def merge_static_traffic(
    aligned_df: pd.DataFrame,
    traffic_df: pd.DataFrame,
    location_decimals: int = 3,
) -> pd.DataFrame:
    """Left-join a static per-station traffic/road dataframe onto the aligned rows."""
    left = aligned_df.copy()
    right = traffic_df.copy()
    left["lat_key"] = left["latitude"].round(location_decimals)
    left["lon_key"] = left["longitude"].round(location_decimals)
    right["lat_key"] = right["latitude"].round(location_decimals)
    right["lon_key"] = right["longitude"].round(location_decimals)
    right = right.drop(columns=["latitude", "longitude"])

    merged = left.merge(right, on=["lat_key", "lon_key"], how="left")
    return merged.drop(columns=["lat_key", "lon_key"])
