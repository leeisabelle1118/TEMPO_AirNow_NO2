"""Test and demonstration script for preprocessing.py and dataset.py.

This script creates synthetic data and demonstrates:
1. Hourly reindexing and gap detection
2. Short-gap imputation vs. long-gap preservation
3. TEMPO availability flagging
4. Dataset sequence generation with gap awareness
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tempo_airnow_no2.preprocessing import process_missing_data_and_gaps, validate_gap_continuity
from src.tempo_airnow_no2.dataset import TemporalGraphDataset, create_dataloaders


def create_synthetic_data_with_gaps():
    """Create synthetic test data with intentional short and long gaps."""
    
    # Create 7 days of hourly data for 2 stations
    base_date = pd.Timestamp("2024-01-01", tz="UTC")
    
    # Station 1: Complete data
    dates_s1 = pd.date_range(base_date, periods=24*7, freq="1h", tz="UTC")
    station1_data = {
        "timestamp": dates_s1,
        "site_id": "SITE_001",
        "latitude": 34.0522,
        "longitude": -118.2437,
        "airnow_no2": np.random.uniform(20, 80, len(dates_s1)),
        "tempo_no2": np.random.uniform(15, 75, len(dates_s1)),
        "blh": np.random.uniform(500, 2000, len(dates_s1)),
        "u10": np.random.uniform(-5, 10, len(dates_s1)),
        "v10": np.random.uniform(-5, 10, len(dates_s1)),
        "t2m": np.random.uniform(10, 30, len(dates_s1)),
        "d2m": np.random.uniform(5, 25, len(dates_s1)),
        "sp": np.random.uniform(100000, 101500, len(dates_s1)),
        "tcc": np.random.uniform(0, 1, len(dates_s1)),
        "thermal_inversion_proxy": np.random.uniform(0, 100, len(dates_s1)),
    }
    
    # Station 2: Data with gaps (3-hour gap + 6-hour gap)
    dates_s2 = pd.date_range(base_date, periods=24*7, freq="1h", tz="UTC")
    station2_data = {
        "timestamp": dates_s2,
        "site_id": "SITE_002",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "airnow_no2": np.random.uniform(20, 80, len(dates_s2)),
        "tempo_no2": np.random.uniform(15, 75, len(dates_s2)),
        "blh": np.random.uniform(500, 2000, len(dates_s2)),
        "u10": np.random.uniform(-5, 10, len(dates_s2)),
        "v10": np.random.uniform(-5, 10, len(dates_s2)),
        "t2m": np.random.uniform(10, 30, len(dates_s2)),
        "d2m": np.random.uniform(5, 25, len(dates_s2)),
        "sp": np.random.uniform(100000, 101500, len(dates_s2)),
        "tcc": np.random.uniform(0, 1, len(dates_s2)),
        "thermal_inversion_proxy": np.random.uniform(0, 100, len(dates_s2)),
    }
    
    # Introduce gaps
    # Short gap: hours 24-26 (3 hours)
    station2_data["airnow_no2"][24:27] = np.nan
    station2_data["blh"][24:27] = np.nan
    
    # Long gap: hours 48-53 (6 hours)
    station2_data["airnow_no2"][48:54] = np.nan
    station2_data["blh"][48:54] = np.nan
    
    # Missing TEMPO in some rows (simulating nighttime/clouds)
    station2_data["tempo_no2"][10:12] = np.nan
    station2_data["tempo_no2"][60:62] = np.nan
    
    df1 = pd.DataFrame(station1_data)
    df2 = pd.DataFrame(station2_data)
    
    return pd.concat([df1, df2], ignore_index=True)


def test_preprocessing():
    """Test the preprocessing pipeline."""
    print("=" * 80)
    print("PREPROCESSING TEST")
    print("=" * 80)
    
    # Create synthetic data
    df_raw = create_synthetic_data_with_gaps()
    print(f"\n1. Created synthetic data:")
    print(f"   - Rows: {len(df_raw)}")
    print(f"   - Stations: {df_raw['site_id'].unique()}")
    print(f"   - Date range: {df_raw['timestamp'].min()} to {df_raw['timestamp'].max()}")
    
    # Apply preprocessing
    df_processed = process_missing_data_and_gaps(
        df_raw,
        station_col="site_id",
        max_gap_hours=3
    )
    print(f"\n2. After preprocessing:")
    print(f"   - New columns: is_target_imputed, tempo_available")
    print(f"   - Rows: {len(df_processed)}")
    
    # Check imputation indicators
    imputed_rows = df_processed[df_processed["is_target_imputed"] == 1]
    tempo_missing = df_processed[df_processed["tempo_available"] == 0]
    print(f"\n3. Imputation indicators:")
    print(f"   - Rows with imputed targets: {len(imputed_rows)}")
    print(f"   - Rows with missing TEMPO (flagged): {len(tempo_missing)}")
    
    # Validate gaps
    gap_info = validate_gap_continuity(df_processed)
    print(f"\n4. Gap validation:")
    print(f"   - Short gaps (≤3 hours): {len(gap_info['short_gaps'])}")
    print(f"   - Long gaps (>3 hours): {len(gap_info['long_gaps'])}")
    
    # Show sample data
    print(f"\n5. Sample of processed data (SITE_002, with gaps):")
    site2_data = df_processed[df_processed["site_id"] == "SITE_002"].iloc[20:30]
    print(site2_data[[
        "timestamp", "airnow_no2", "is_target_imputed", "tempo_no2", "tempo_available"
    ]].to_string(index=False))
    
    return df_processed


def test_dataset(df_processed):
    """Test the TemporalGraphDataset."""
    print("\n" + "=" * 80)
    print("DATASET TEST")
    print("=" * 80)
    
    # Define features
    feature_columns = [
        "airnow_no2", "tempo_no2", "blh", "u10", "v10",
        "t2m", "d2m", "sp", "tcc", "thermal_inversion_proxy"
    ]
    
    # Create dataset
    dataset = TemporalGraphDataset(
        dataframe=df_processed,
        feature_columns=feature_columns,
        sequence_length=24,  # 24-hour lookback
        target_column="airnow_no2",
        timestamp_column="timestamp",
        station_column="site_id",
        is_imputed_column="is_target_imputed",
        validate_contiguity=True,
    )
    
    print(f"\n1. Dataset created with sequence_length=24:")
    stats = dataset.summary_stats()
    for key, value in stats.items():
        print(f"   - {key}: {value}")
    
    print(f"\n2. Valid samples: {len(dataset)}")
    
    # Get a sample
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"\n3. Sample 0 structure:")
        print(f"   - X shape: {sample['X'].shape}")
        print(f"   - y value: {sample['y'].item():.2f} ppb")
        print(f"   - timestamp: {sample['timestamp']}")
        print(f"   - station: {sample['station']}")
        print(f"   - is_imputed: {sample['is_imputed']}")
        
        # Show first few timesteps of X
        print(f"\n4. First 5 timesteps of sample 0 (all features):")
        print(f"   Shape: (sequence_length={sample['X'].shape[0]}, features={sample['X'].shape[1]})")
        print(f"   First row values: {sample['X'][0].numpy()}")
    
    # Test collate function
    print(f"\n5. Testing DataLoader batch creation:")
    from torch.utils.data import DataLoader
    loader = DataLoader(
        dataset,
        batch_size=4,
        collate_fn=dataset.get_collate_fn(),
    )
    
    for batch in loader:
        print(f"   - Batch X shape: {batch['X'].shape}")
        print(f"   - Batch y shape: {batch['y'].shape}")
        print(f"   - Metadata keys: {list(batch['metadata'].keys())}")
        break


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("PREPROCESSING & DATASET VALIDATION TEST SUITE")
    print("=" * 80)
    
    # Test preprocessing
    df_processed = test_preprocessing()
    
    # Test dataset
    test_dataset(df_processed)
    
    print("\n" + "=" * 80)
    print("✓ ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
