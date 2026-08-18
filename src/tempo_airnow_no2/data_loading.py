from pathlib import Path
import re

import numpy as np
import pandas as pd

from .features import engineer_features


DEFAULT_TIME_COL = "timestamp"
DEFAULT_STATION_COL = "station_id"
DEFAULT_TEMPO_COL = "tempo_no2"
DEFAULT_TARGET_COL = "airnow_no2"

TIME_CANDIDATES = ["timestamp", "time", "time_utc", "datetime", "scan_time"]
LAT_CANDIDATES = ["latitude", "lat", "Latitude", "Lat"]
LON_CANDIDATES = ["longitude", "lon", "Longitude", "Lon"]
AIRNOW_TIME_CANDIDATES = ["timestamp", "datetime", "time", "date_utc"]
AIRNOW_LAT_CANDIDATES = ["latitude", "lat", "Latitude", "Lat"]
AIRNOW_LON_CANDIDATES = ["longitude", "lon", "Longitude", "Lon"]
AIRNOW_NO2_CANDIDATES = ["airnow_no2", "no2", "no2_concentration", "sample_measurement"]


def build_modeling_dataframe(
    tempo_root: str | Path,
    airnow_root: str | Path,
    output_csv: str | Path | None = None,
    time_tolerance: str = "30min",
    location_decimals: int = 2,
    include_spike_features: bool = True,
) -> pd.DataFrame:
    """Load TEMPO/AirNow data from directories and align by time and location."""
    tempo_df = load_tempo_directory(tempo_root)
    airnow_df = load_airnow_directory(airnow_root)

    aligned = align_tempo_airnow(
        tempo_df=tempo_df,
        airnow_df=airnow_df,
        time_tolerance=time_tolerance,
        location_decimals=location_decimals,
    )
    aligned = engineer_features(
        aligned,
        timestamp_col=DEFAULT_TIME_COL,
        tempo_col=DEFAULT_TEMPO_COL,
        station_col=DEFAULT_STATION_COL,
        lat_col="latitude",
        lon_col="longitude",
        include_spike_features=include_spike_features,
    )

    if output_csv:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        aligned.to_csv(output_path, index=False)

    return aligned


def load_tempo_directory(tempo_root: str | Path) -> pd.DataFrame:
    """Read all TEMPO NO2_L3_V03 files from a directory tree."""
    files = _discover_files(tempo_root, ["*.csv", "*.nc", "*.nc4", "*.h5", "*.hdf5"])
    if not files:
        raise ValueError(f"No TEMPO files found under: {tempo_root}")

    parts = [load_tempo_no2_l3_v03(path) for path in files]
    return pd.concat(parts, ignore_index=True)


def load_airnow_directory(airnow_root: str | Path) -> pd.DataFrame:
    """Read all AirNow CSV files from a directory tree and keep NO2 records."""
    files = _discover_files(airnow_root, ["*.csv"])
    if not files:
        raise ValueError(f"No AirNow CSV files found under: {airnow_root}")

    frames = [pd.read_csv(path) for path in files]
    raw = pd.concat(frames, ignore_index=True)
    return extract_airnow_features(raw)


def extract_airnow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract timestamp, location, and AirNow NO2 target values."""
    time_col = _find_first_existing(df, AIRNOW_TIME_CANDIDATES)
    lat_col = _find_first_existing(df, AIRNOW_LAT_CANDIDATES)
    lon_col = _find_first_existing(df, AIRNOW_LON_CANDIDATES)
    no2_col = _find_first_existing(df, AIRNOW_NO2_CANDIDATES)

    if no2_col is None:
        no2_matches = [
            c for c in df.columns if re.search(r"(no2|nitrogen.?dioxide)", c, flags=re.IGNORECASE)
        ]
        if no2_matches:
            no2_col = no2_matches[0]

    if not time_col:
        raise ValueError(f"No AirNow timestamp column found. Tried: {AIRNOW_TIME_CANDIDATES}")
    if not lat_col or not lon_col:
        raise ValueError(
            "AirNow latitude/longitude columns not found. "
            f"Tried lat={AIRNOW_LAT_CANDIDATES}, lon={AIRNOW_LON_CANDIDATES}"
        )
    if not no2_col:
        raise ValueError("No AirNow NO2 column found.")

    out = df[[time_col, lat_col, lon_col, no2_col]].copy()
    out = out.rename(
        columns={
            time_col: DEFAULT_TIME_COL,
            lat_col: "latitude",
            lon_col: "longitude",
            no2_col: DEFAULT_TARGET_COL,
        }
    )

    out[DEFAULT_TIME_COL] = pd.to_datetime(out[DEFAULT_TIME_COL], utc=True, errors="coerce")
    out[DEFAULT_TARGET_COL] = pd.to_numeric(out[DEFAULT_TARGET_COL], errors="coerce")
    out = out.dropna(subset=[DEFAULT_TIME_COL, "latitude", "longitude", DEFAULT_TARGET_COL])
    return out.reset_index(drop=True)


def align_tempo_airnow(
    tempo_df: pd.DataFrame,
    airnow_df: pd.DataFrame,
    time_tolerance: str = "30min",
    location_decimals: int = 2,
) -> pd.DataFrame:
    """Align TEMPO observations to AirNow NO2 by rounded location and nearest time."""
    tempo = tempo_df.copy()
    airnow = airnow_df.copy()

    # Coerce both sides to the same dtype — V04 returns us, AirNow returns ns.
    for frame in (tempo, airnow):
        frame[DEFAULT_TIME_COL] = pd.to_datetime(
            frame[DEFAULT_TIME_COL], utc=True
        ).astype("datetime64[us, UTC]")
        frame["lat_key"] = frame["latitude"].round(location_decimals)
        frame["lon_key"] = frame["longitude"].round(location_decimals)

    tempo = tempo.sort_values(DEFAULT_TIME_COL)
    airnow = airnow.sort_values(DEFAULT_TIME_COL)

    aligned = pd.merge_asof(
        tempo,
        airnow,
        on=DEFAULT_TIME_COL,
        by=["lat_key", "lon_key"],
        direction="nearest",
        tolerance=pd.Timedelta(time_tolerance.replace("H", "h")),
        suffixes=("_tempo", "_airnow"),
    )

    aligned = aligned.dropna(subset=[DEFAULT_TARGET_COL]).copy()
    aligned = aligned.rename(columns={"latitude_tempo": "latitude", "longitude_tempo": "longitude"})

    if "latitude_airnow" in aligned.columns:
        aligned = aligned.drop(columns=["latitude_airnow"])
    if "longitude_airnow" in aligned.columns:
        aligned = aligned.drop(columns=["longitude_airnow"])

    aligned = aligned.drop(columns=["lat_key", "lon_key"])
    columns = [DEFAULT_TIME_COL, "latitude", "longitude", DEFAULT_TEMPO_COL, DEFAULT_TARGET_COL]
    other_cols = [c for c in aligned.columns if c not in columns]
    return aligned[columns + other_cols].reset_index(drop=True)


def load_tempo_no2_l3_v03(
    tempo_path: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Load TEMPO NO2_L3_V03 observations and keep core modeling features.

    Output columns include standardized timestamp/location fields and NO2-related values.
    Supports CSV and NetCDF-like files (.nc, .nc4, .h5, .hdf5).
    """
    tempo_path = Path(tempo_path)

    if tempo_path.suffix.lower() == ".csv":
        raw = pd.read_csv(tempo_path)
    elif tempo_path.suffix.lower() in {".nc", ".nc4", ".h5", ".hdf5"}:
        raw = _read_tempo_netcdf(tempo_path)
    else:
        raise ValueError(
            "Unsupported TEMPO input format. Use .csv, .nc, .nc4, .h5, or .hdf5."
        )

    features = extract_tempo_features(raw)

    if output_csv:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(output_path, index=False)

    return features


def extract_tempo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract timestamp, location, and NO2-related values from TEMPO observations."""
    time_col = _find_first_existing(df, TIME_CANDIDATES)
    lat_col = _find_first_existing(df, LAT_CANDIDATES)
    lon_col = _find_first_existing(df, LON_CANDIDATES)
    no2_cols = [
        c for c in df.columns if re.search(r"(no2|nitrogen.?dioxide)", c, flags=re.IGNORECASE)
    ]

    if not time_col:
        raise ValueError(f"No timestamp column found. Tried: {TIME_CANDIDATES}")
    if not lat_col or not lon_col:
        raise ValueError(
            f"Latitude/longitude columns not found. Tried lat={LAT_CANDIDATES}, lon={LON_CANDIDATES}"
        )
    if not no2_cols:
        raise ValueError("No NO2-related columns found in TEMPO observations.")

    keep_cols = [time_col, lat_col, lon_col] + no2_cols
    optional_related = ["qa_value", "quality_flag", "cloud_fraction"]
    keep_cols.extend([col for col in optional_related if col in df.columns])

    out = df.loc[:, _dedupe_preserve_order(keep_cols)].copy()
    out = out.rename(columns={time_col: DEFAULT_TIME_COL, lat_col: "latitude", lon_col: "longitude"})

    primary_no2 = no2_cols[0]
    if primary_no2 != DEFAULT_TEMPO_COL:
        out = out.rename(columns={primary_no2: DEFAULT_TEMPO_COL})

    out[DEFAULT_TIME_COL] = pd.to_datetime(out[DEFAULT_TIME_COL], utc=True, errors="coerce")
    out = out.dropna(subset=[DEFAULT_TIME_COL, "latitude", "longitude", DEFAULT_TEMPO_COL])
    return out.reset_index(drop=True)


def merge_tempo_airnow(
    tempo_csv: str | Path,
    airnow_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Merge TEMPO and AirNow records on station and timestamp."""
    tempo_df = pd.read_csv(tempo_csv)
    airnow_df = pd.read_csv(airnow_csv)

    _validate_columns(tempo_df, [DEFAULT_STATION_COL, DEFAULT_TIME_COL, DEFAULT_TEMPO_COL], "TEMPO")
    _validate_columns(airnow_df, [DEFAULT_STATION_COL, DEFAULT_TIME_COL, DEFAULT_TARGET_COL], "AirNow")

    tempo_df[DEFAULT_TIME_COL] = pd.to_datetime(tempo_df[DEFAULT_TIME_COL], utc=True, errors="coerce")
    airnow_df[DEFAULT_TIME_COL] = pd.to_datetime(airnow_df[DEFAULT_TIME_COL], utc=True, errors="coerce")

    merged = pd.merge(
        tempo_df,
        airnow_df,
        on=[DEFAULT_STATION_COL, DEFAULT_TIME_COL],
        how="inner",
        suffixes=("_tempo", "_airnow"),
    ).dropna(subset=[DEFAULT_TEMPO_COL, DEFAULT_TARGET_COL])

    if output_csv:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output_path, index=False)

    return merged


def load_feature_table(
    dataset_csv: str | Path,
    target_col: str = DEFAULT_TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load a merged table and split it into features and target."""
    df = pd.read_csv(dataset_csv)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' was not found in {dataset_csv}.")

    features = df.drop(columns=[target_col]).copy()

    for col in [DEFAULT_TIME_COL, DEFAULT_STATION_COL]:
        if col in features.columns:
            features = features.drop(columns=[col])

    numeric_features = features.select_dtypes(include=["number"]).copy()
    if numeric_features.empty:
        raise ValueError("No numeric feature columns were found after preprocessing.")

    target = df[target_col]
    return numeric_features, target, df


def _read_tempo_netcdf(path: Path) -> pd.DataFrame:
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "xarray is required to read NetCDF TEMPO files. Install with: pip install xarray netCDF4"
        ) from exc

    with xr.open_dataset(path) as ds:
        df = ds.to_dataframe().reset_index()
    return df


def _discover_files(root: str | Path, patterns: list[str]) -> list[Path]:
    root = Path(root)
    files: list[Path] = []
    for pattern in patterns:
        files.extend(root.rglob(pattern))
    return sorted([path for path in files if path.is_file()])


def _find_first_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _validate_columns(df: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{label} CSV is missing required columns: {missing}")


# ─── Real-data pipeline (TEMPO nc4 + AirNow nc) ──────────────────────────────

def build_real_modeling_dataframe(
    tempo_root: str | Path,
    airnow_root: str | Path,
    output_csv: str | Path | None = None,
    time_tolerance: str = "2H",
    include_spike_features: bool = True,
    date_start: str | None = None,
    date_end: str | None = None,
    meteo_root: str | Path | None = None,
    era5_d2m_tcc_path: str | Path | None = None,
    era5_ca_root: str | Path | None = None,
    grip_asc_path: str | Path | None = None,
    traffic_aadt_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build modeling dataframe from real TEMPO nc4 and AirNow nc files.

    Station-first: loads AirNow stations, then extracts TEMPO at those
    lat/lon locations only — keeps memory bounded at ~174 rows per scan.

    If meteo_root is given, also extracts MERRA-2 surface pressure and
    1000hPa wind/temperature at station locations (see meteo_loading.py)
    and merges them in on station + nearest timestamp.

    If era5_d2m_tcc_path / era5_ca_root are given, also merges in genuine
    ERA5 dewpoint + cloud cover (full station coverage) and ERA5
    wind/temp/boundary-layer-height (California stations only — see
    era5_loading.py for why) on the same station + nearest timestamp basis.

    If grip_asc_path / traffic_aadt_path are given, also merges in static
    (non-temporal) road density (global coverage) and Caltrans traffic AADT
    (California stations only) — see traffic_loading.py.
    """
    print("Loading AirNow ...", flush=True)
    airnow_df = load_airnow_nc_directory(
        airnow_root, date_start=date_start, date_end=date_end
    )
    if airnow_df.empty:
        raise ValueError(f"No AirNow data loaded from: {airnow_root}")

    stations = (
        airnow_df[["latitude", "longitude"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"  {len(airnow_df):,} AirNow rows, {len(stations)} unique stations", flush=True)

    print("Extracting TEMPO at station locations ...", flush=True)
    tempo_df = extract_tempo_at_stations(
        tempo_root, stations, date_start=date_start, date_end=date_end
    )
    if tempo_df.empty:
        raise ValueError(f"No valid TEMPO data extracted from: {tempo_root}")
    print(f"  {len(tempo_df):,} TEMPO station-observations", flush=True)

    print("Aligning TEMPO and AirNow ...", flush=True)
    aligned = align_tempo_airnow(
        tempo_df=tempo_df,
        airnow_df=airnow_df,
        time_tolerance=time_tolerance,
        location_decimals=3,
    )
    if aligned.empty:
        raise ValueError("Spatial/temporal alignment produced no matching rows.")
    print(f"  {len(aligned):,} aligned rows", flush=True)

    aligned = _drop_tempo_artefacts(aligned)

    if meteo_root:
        from .meteo_loading import extract_merra2_at_stations, merge_meteo

        print("Extracting MERRA-2 meteorology at station locations ...", flush=True)
        meteo_df = extract_merra2_at_stations(
            meteo_root, stations, date_start=date_start, date_end=date_end
        )
        if meteo_df.empty:
            raise ValueError(f"No valid MERRA-2 data extracted from: {meteo_root}")
        print(f"  {len(meteo_df):,} MERRA-2 station-observations", flush=True)

        print("Merging MERRA-2 onto aligned TEMPO/AirNow rows ...", flush=True)
        aligned = merge_meteo(aligned, meteo_df)
        for col in ("sp", "u_1000hpa", "v_1000hpa", "t_1000hpa"):
            null_pct = 100 * aligned[col].isna().mean()
            print(f"  {col}: {null_pct:.1f}% null after merge", flush=True)

    if era5_d2m_tcc_path:
        from .era5_loading import extract_era5_broad_at_stations
        from .meteo_loading import merge_meteo

        print("Extracting ERA5 d2m/tcc (full coverage) at station locations ...", flush=True)
        era5_broad_df = extract_era5_broad_at_stations(era5_d2m_tcc_path, stations)
        print(f"  {len(era5_broad_df):,} ERA5 d2m/tcc station-observations", flush=True)
        aligned = merge_meteo(aligned, era5_broad_df, time_tolerance="30min")
        for col in ("d2m", "tcc"):
            null_pct = 100 * aligned[col].isna().mean()
            print(f"  {col}: {null_pct:.1f}% null after merge", flush=True)

    if era5_ca_root:
        from .era5_loading import extract_era5_ca_at_stations
        from .meteo_loading import merge_meteo

        print("Extracting ERA5 u10/v10/t2m/blh (California only) at station locations ...", flush=True)
        era5_ca_df = extract_era5_ca_at_stations(
            era5_ca_root, stations, date_start=date_start, date_end=date_end
        )
        if not era5_ca_df.empty:
            print(f"  {len(era5_ca_df):,} ERA5-CA station-observations", flush=True)
            aligned = merge_meteo(aligned, era5_ca_df, time_tolerance="30min")
            for col in ("u10", "v10", "t2m", "blh"):
                null_pct = 100 * aligned[col].isna().mean()
                print(f"  {col}: {null_pct:.1f}% null after merge", flush=True)

    if grip_asc_path:
        from .traffic_loading import extract_grip_road_density_at_stations, merge_static_traffic

        print("Extracting GRIP4 road density (global coverage) at station locations ...", flush=True)
        grip_df = extract_grip_road_density_at_stations(grip_asc_path, stations)
        aligned = merge_static_traffic(aligned, grip_df)
        null_pct = 100 * aligned["road_density"].isna().mean()
        print(f"  road_density: {null_pct:.1f}% null after merge", flush=True)

    if traffic_aadt_path:
        from .traffic_loading import extract_traffic_aadt_at_stations, merge_static_traffic

        print("Extracting Caltrans traffic AADT (California only) at station locations ...", flush=True)
        aadt_df = extract_traffic_aadt_at_stations(traffic_aadt_path, stations)
        if not aadt_df.empty:
            aligned = merge_static_traffic(aligned, aadt_df)
            null_pct = 100 * aligned["traffic_aadt"].isna().mean()
            print(f"  traffic_aadt: {null_pct:.1f}% null after merge", flush=True)

    if include_spike_features:
        aligned = engineer_features(
            aligned,
            timestamp_col=DEFAULT_TIME_COL,
            tempo_col=DEFAULT_TEMPO_COL,
            station_col=DEFAULT_STATION_COL,
            lat_col="latitude",
            lon_col="longitude",
            include_spike_features=True,
        )

    if output_csv:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        aligned.to_csv(out, index=False)

    return aligned


def load_airnow_nc_directory(
    airnow_root: str | Path,
    date_start: str | None = None,
    date_end: str | None = None,
) -> pd.DataFrame:
    """Load all AirNow daily .nc files into a flat (timestamp, lat, lon, no2) dataframe."""
    files = _discover_files(airnow_root, ["*.nc"])
    if not files:
        raise ValueError(f"No AirNow .nc files found under: {airnow_root}")
    if date_start or date_end:
        files = _filter_files_by_date(files, r"(\d{8})", "%Y%m%d", date_start, date_end)
    parts = [_read_airnow_nc(f) for f in files]
    valid = [p for p in parts if p is not None and not p.empty]
    return pd.concat(valid, ignore_index=True) if valid else pd.DataFrame()


def _read_airnow_nc(path: Path) -> pd.DataFrame | None:
    """Read AirNow daily nc (time×site) and return long-format dataframe."""
    try:
        import xarray as xr
        with xr.open_dataset(path) as ds:
            times = np.array(pd.to_datetime(ds.time.values))
            lats = ds.latitude.values.astype(np.float64)
            lons = ds.longitude.values.astype(np.float64)
            no2 = ds.no2.values.astype(np.float64)         # (time, site)
            site_names = ds.site_name.values.astype(str)
        n_times, n_sites = no2.shape
        df = pd.DataFrame({
            DEFAULT_TIME_COL:  np.repeat(times, n_sites),
            "latitude":        np.tile(lats, n_times),
            "longitude":       np.tile(lons, n_times),
            DEFAULT_TARGET_COL: no2.ravel(),
            DEFAULT_STATION_COL: np.tile(site_names, n_times),
        })
        df[DEFAULT_TIME_COL] = pd.to_datetime(df[DEFAULT_TIME_COL], utc=True)
        df = df.dropna(subset=[DEFAULT_TARGET_COL])
        return df[df[DEFAULT_TARGET_COL] >= 0].reset_index(drop=True)
    except Exception:
        return None


def extract_tempo_at_stations(
    tempo_root: str | Path,
    stations_df: pd.DataFrame,
    date_start: str | None = None,
    date_end: str | None = None,
) -> pd.DataFrame:
    """Extract TEMPO NO2 at AirNow station locations (one pixel per station per scan).

    Precomputes nearest TEMPO grid index per station once, then applies the same
    index mapping to every file — avoids loading the full 1.5 M-pixel grid.
    """
    import netCDF4 as nc4

    files = _discover_files(tempo_root, ["*.nc4", "*.nc"])
    if not files:
        raise ValueError(f"No TEMPO .nc4 files found under: {tempo_root}")
    if date_start or date_end:
        files = _filter_files_by_date(
            files, r"_(\d{8}T\d{6})Z_", "%Y%m%dT%H%M%S", date_start, date_end
        )

    station_lats = stations_df["latitude"].values.astype(np.float64)
    station_lons = stations_df["longitude"].values.astype(np.float64)

    with nc4.Dataset(str(files[0])) as ds:
        grid_lats = np.array(ds.variables["latitude"][:], dtype=np.float64)
        grid_lons = np.array(ds.variables["longitude"][:], dtype=np.float64)

    # Nearest-neighbour grid index per station (vectorised, computed once)
    lat_idx = np.argmin(np.abs(grid_lats[:, None] - station_lats[None, :]), axis=0)
    lon_idx = np.argmin(np.abs(grid_lons[:, None] - station_lons[None, :]), axis=0)

    parts = []
    n = len(files)
    for i, path in enumerate(files):
        if (i + 1) % 500 == 0 or (i + 1) == n:
            print(f"  TEMPO {i+1}/{n} ...", flush=True)
        chunk = _read_tempo_at_indices(path, lat_idx, lon_idx, station_lats, station_lons)
        if chunk is not None and not chunk.empty:
            parts.append(chunk)

    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=[DEFAULT_TIME_COL, "latitude", "longitude", DEFAULT_TEMPO_COL])
    )


def _read_tempo_at_indices(
    path: Path,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    station_lats: np.ndarray,
    station_lons: np.ndarray,
) -> pd.DataFrame | None:
    """Read one TEMPO nc4 file, extract NO2 + QA at precomputed station grid indices."""
    import netCDF4 as nc4

    try:
        with nc4.Dataset(str(path)) as ds:
            t_var = ds.variables["time"]
            time_val = pd.Timestamp(
                str(nc4.num2date(t_var[:], t_var.units)[0])
            ).tz_localize("UTC")
            prod = ds.groups["product"]
            # Read full 2-D slice once; numpy fancy-index is much faster than looped scalar reads
            no2_full = np.ma.filled(
                prod.variables["vertical_column_troposphere"][0], np.nan
            )
            qa_full = np.ma.filled(
                prod.variables["main_data_quality_flag"][0], -1
            ).astype(np.int16)

        values  = no2_full[lat_idx, lon_idx]
        qa_vals = qa_full[lat_idx, lon_idx]

        df = pd.DataFrame({
            DEFAULT_TIME_COL:  time_val,
            "latitude":        station_lats,
            "longitude":       station_lons,
            DEFAULT_TEMPO_COL: values,
            "qa_value":        qa_vals,
        })
        df = df[(df["qa_value"] == 0) & (df[DEFAULT_TEMPO_COL] > 0)].drop(
            columns=["qa_value"]
        )
        return df if not df.empty else None
    except Exception:
        return None


def _drop_tempo_artefacts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where TEMPO NO2 exceeds physical plausibility (~5e16 mol/cm²).

    QA flag == 0 should exclude these but ~670 rows slip through in V03.
    AirNow spikes are real near-road events and are kept intentionally.
    """
    col = DEFAULT_TEMPO_COL
    if col not in df.columns:
        return df
    before = len(df)
    df = df[df[col] <= 5e16].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped} TEMPO artefact rows (tempo_no2 > 5e16)", flush=True)
    return df


def _filter_files_by_date(
    files: list[Path],
    date_pattern: str,
    date_format: str,
    date_start: str | None,
    date_end: str | None,
) -> list[Path]:
    """Filter a file list to those whose name-embedded date falls within [date_start, date_end]."""
    t0 = pd.Timestamp(date_start, tz="UTC") if date_start else None
    t1 = pd.Timestamp(date_end,   tz="UTC") if date_end   else None
    result = []
    for f in files:
        m = re.search(date_pattern, f.name)
        if not m:
            result.append(f)
            continue
        try:
            dt = pd.Timestamp(
                pd.to_datetime(m.group(1), format=date_format, utc=True)
            )
        except Exception:
            result.append(f)
            continue
        if t0 and dt < t0:
            continue
        if t1 and dt > t1:
            continue
        result.append(f)
    return result
