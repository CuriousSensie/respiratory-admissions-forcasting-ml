"""
Data Merger Module

This module handles merging EPA AQI, ESSENCE respiratory, and NOAA weather data.
It provides functions to:
1. Merge EPA weekly AQI data with ESSENCE weekly respiratory data
2. Merge weather data with the combined dataset
3. Save final processed datasets in multiple formats

Author: Hasnaat Khalid
"""

import pandas as pd
from pathlib import Path


def merge_epa_essence_weather(epa_weekly, essence_agg, weather_weekly):
    """
    Merge EPA weekly AQI data, ESSENCE weekly respiratory data, and NOAA weather data.

    Merge strategy:
    1. First merge EPA AQI with ESSENCE respiratory data
       - Join on week_start and week_end (both datasets use MMWR weeks)
       - Use left join from ESSENCE (keep all respiratory weeks)
    2. Then merge weather data
       - Join on mmwr_year and mmwr_week
       - Use left join (keep all existing weeks)
       - This ensures we have respiratory data for all weeks, even if EPA or weather data missing

    Args:
        epa_weekly (pd.DataFrame): Weekly EPA AQI data
        essence_agg (pd.DataFrame): Weekly ESSENCE respiratory data
        weather_weekly (pd.DataFrame): Weekly NOAA weather data

    Returns:
        pd.DataFrame: Merged dataset with AQI, respiratory metrics, and weather data
    """
    print("\n" + "=" * 80)
    print("STEP 6: Merging EPA AQI, ESSENCE respiratory, and NOAA weather data")
    print("=" * 80)

    # Convert week_start and week_end to same type for merging
    epa_weekly['week_start'] = pd.to_datetime(epa_weekly['week_start'])
    epa_weekly['week_end'] = pd.to_datetime(epa_weekly['week_end'])

    # Step 1: Merge EPA AQI with ESSENCE (keep all ESSENCE weeks)
    merged = essence_agg.merge(
        epa_weekly,
        how='left',
        on=['week_start', 'week_end', 'mmwr_year', 'mmwr_week']
    )

    print(f"\nStep 1 - EPA + ESSENCE merge results:")
    print(f"  Total merged rows: {len(merged):,}")
    print(f"  Weeks with both EPA and ESSENCE data: {merged['aqi_mean'].notna().sum():,}")
    print(f"  Weeks missing EPA data: {merged['aqi_mean'].isna().sum():,}")

    # Step 2: Merge weather data (keep all existing weeks)
    merged = merged.merge(
        weather_weekly,
        how='left',
        on=['mmwr_year', 'mmwr_week']
    )

    print(f"\nStep 2 - Adding weather data:")
    print(f"  Total merged rows: {len(merged):,}")

    # Check for weather data availability
    weather_cols = [col for col in merged.columns if any(
        col.startswith(prefix) for prefix in ['tavg_', 'tmax_', 'tmin_', 'prcp_', 'wind_']
    )]
    if weather_cols:
        sample_weather_col = weather_cols[0]
        print(f"  Weeks with weather data: {merged[sample_weather_col].notna().sum():,}")
        print(f"  Weeks missing weather data: {merged[sample_weather_col].isna().sum():,}")

    # Handle duplicate week_start and week_end columns from weather merge
    # Keep the original week_start and week_end from ESSENCE/EPA
    if 'week_start_x' in merged.columns:
        merged = merged.drop(columns=['week_start_y', 'week_end_y'])
        merged = merged.rename(columns={'week_start_x': 'week_start', 'week_end_x': 'week_end'})

    # Sort by date for time series analysis
    merged = merged.sort_values(['week_start', 'visit_type', 'respiratory_category'])

    print(f"\nFinal merged dataset:")
    print(f"  Total columns: {len(merged.columns)}")
    print(f"  Date range: {merged['week_start'].min()} to {merged['week_start'].max()}")

    return merged


def save_final_dataset(merged, output_path="data/processed/final_climate_aqi_health.parquet"):
    """
    Save the final processed and merged dataset with AQI, respiratory health, and weather data.

    This is the unified dataset containing:
    - Respiratory health data (ESSENCE)
    - AQI data (EPA)
    - Weather data (NOAA Climate Daily)
    - Lag features
    - Rolling features
    - Seasonal features
    - Time features

    Args:
        merged (pd.DataFrame): Final processed dataset with all features
        output_path (str): Path to save the final parquet file
    """
    print("\n" + "=" * 80)
    print("STEP 9: Saving Final Processed Dataset with Weather Data")
    print("=" * 80)

    # Ensure processed directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save as parquet (primary format for efficient storage and faster loading)
    merged.to_parquet(output_path, index=False)
    print(f"\n✓ Saved final dataset to: {output_path}")
    print(f"  File size: {Path(output_path).stat().st_size / (1024*1024):.2f} MB")
    print(f"  Columns: {len(merged.columns)}")
    print(f"  Rows: {len(merged):,}")

    # Also save as CSV for easy inspection
    csv_path = output_path.replace('.parquet', '.csv')
    merged.to_csv(csv_path, index=False)
    print(f"\n✓ Also saved as CSV: {csv_path}")
    print(f"  File size: {Path(csv_path).stat().st_size / (1024*1024):.2f} MB")

    # Save column list for reference
    columns_path = output_path.replace('.parquet', '_columns.txt')
    with open(columns_path, 'w') as f:
        f.write("Column List for Final Dataset (AQI + Health + Weather)\n")
        f.write("=" * 80 + "\n\n")
        for i, col in enumerate(merged.columns, 1):
            f.write(f"{i}. {col}\n")
    print(f"\n✓ Saved column list to: {columns_path}")
