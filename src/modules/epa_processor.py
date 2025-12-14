"""
EPA AQS Data Processing Module

This module handles loading, filtering, and aggregating EPA Air Quality System (AQS) data.
It provides functions to:
1. Load and merge yearly EPA AQS CSV files
2. Filter data for Chicago metropolitan area (CBSA code 16980)
3. Aggregate daily AQI data to weekly (MMWR weeks)

Author: Hasnaat Khalid
"""

import pandas as pd
from pathlib import Path


def load_and_merge_epa_aqs(data_dir="data/raw/epa_aqs/"):
    """
    Load all yearly EPA AQS CSV files and merge into a single DataFrame.

    Steps:
    1. Find all CSV files in the EPA AQS directory
    2. Load each file and standardize column names
    3. Concatenate all yearly data into one DataFrame
    4. Parse dates as datetime
    5. Filter for Chicago CBSA (code 16980)
    6. Remove duplicate records

    Args:
        data_dir (str): Path to directory containing EPA AQS yearly CSV files

    Returns:
        pd.DataFrame: Merged and filtered EPA data for Chicago
    """
    print("=" * 80)
    print("STEP 1: Loading and merging EPA AQS yearly data (2015-2025)")
    print("=" * 80)

    # Get all CSV files from EPA AQS directory
    files = sorted(Path(data_dir).glob("*.csv"))
    print(f"Found {len(files)} EPA AQS yearly files")

    df_list = []

    # Load each yearly file
    for f in files:
        print(f"  Loading: {f.name}")
        df = pd.read_csv(f)

        # Standardize column names: lowercase, replace spaces with underscores
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

        df_list.append(df)

    # Concatenate all yearly DataFrames
    epa = pd.concat(df_list, ignore_index=True)
    print(f"\nTotal rows after merging: {len(epa):,}")
    print(f"Date range: {epa['date'].min()} to {epa['date'].max()}")

    return epa


def filter_chicago_cbsa(epa_df, cbsa_code=16980):
    """
    Filter EPA AQS data for Chicago metropolitan area.

    Steps:
    1. Parse date column as datetime
    2. Filter by CBSA code 16980 (Chicago-Naperville-Elgin, IL-IN-WI)
    3. Remove duplicate records (same date + site + parameter)
    4. Coerce AQI to numeric (handle any non-numeric values)

    Args:
        epa_df (pd.DataFrame): Merged EPA AQS data
        cbsa_code (int): CBSA code for Chicago (default: 16980)

    Returns:
        pd.DataFrame: Filtered Chicago daily AQI data
    """
    print("\n" + "=" * 80)
    print(f"STEP 2: Filtering for Chicago CBSA (code {cbsa_code})")
    print("=" * 80)

    # Parse date column to datetime
    epa_df['date'] = pd.to_datetime(epa_df['date'])

    # Filter for Chicago CBSA
    epa_chicago = epa_df[epa_df['cbsa_code'] == cbsa_code].copy()
    print(f"Rows for Chicago CBSA: {len(epa_chicago):,}")

    # Coerce AQI to numeric (handles missing or non-numeric values)
    epa_chicago['aqi'] = pd.to_numeric(epa_chicago['aqi'], errors='coerce')

    # Remove duplicates (same date, site, and parameter)
    # This handles cases where multiple readings exist for the same location
    initial_rows = len(epa_chicago)
    epa_chicago = epa_chicago.drop_duplicates(
        subset=['date', 'defining_site', 'defining_parameter']
    )
    duplicates_removed = initial_rows - len(epa_chicago)
    print(f"Duplicates removed: {duplicates_removed:,}")
    print(f"Final Chicago daily rows: {len(epa_chicago):,}")

    # Display column info
    print(f"\nColumns in Chicago daily data:")
    print(epa_chicago.columns.tolist())

    # Display data quality summary
    print(f"\nData Quality Summary:")
    print(f"  Missing AQI values: {epa_chicago['aqi'].isna().sum():,}")
    print(f"  Unique dates: {epa_chicago['date'].nunique():,}")
    print(f"  Unique defining parameters: {epa_chicago['defining_parameter'].nunique()}")
    print(f"  Parameters: {epa_chicago['defining_parameter'].unique().tolist()}")

    return epa_chicago


def aggregate_to_weekly_mmwr(epa_chicago_daily):
    """
    Aggregate daily EPA AQI data to weekly data using MMWR week convention.

    MMWR Week (CDC Morbidity and Mortality Weekly Report):
    - Weeks run Sunday through Saturday (week-ending Saturday)
    - This aligns with the ESSENCE weekly respiratory data format
    - Uses pandas Period 'W-SAT' for week-ending Saturday

    Aggregations performed:
    - aqi_mean: Average AQI over the week
    - aqi_max: Maximum AQI during the week
    - aqi_median: Median AQI for the week
    - aqi_std: Standard deviation of AQI (measure of variability)
    - days_reported: Number of days with AQI data in the week
    - num_sites_reporting_mean: Average number of sites reporting
    - coverage_ratio: Fraction of week covered (days_reported / 7)

    Args:
        epa_chicago_daily (pd.DataFrame): Daily Chicago AQI data

    Returns:
        pd.DataFrame: Weekly aggregated AQI data
    """
    print("\n" + "=" * 80)
    print("STEP 3: Aggregating daily AQI to weekly (MMWR weeks)")
    print("=" * 80)

    # Create week-ending date using W-SAT (week ending Saturday)
    # This aligns with MMWR week convention used in ESSENCE data
    epa_chicago_daily['week_end'] = (
        epa_chicago_daily['date']
        .dt.to_period('W-SAT')
        .apply(lambda r: r.end_time.date())
    )

    print(f"Date range: {epa_chicago_daily['date'].min()} to {epa_chicago_daily['date'].max()}")
    print(f"Number of unique weeks: {epa_chicago_daily['week_end'].nunique()}")

    # Group by week_end and aggregate multiple metrics
    weekly = epa_chicago_daily.groupby('week_end').agg(
        aqi_mean=('aqi', 'mean'),              # Average AQI
        aqi_max=('aqi', 'max'),                # Maximum AQI (worst air quality day)
        aqi_median=('aqi', 'median'),          # Median AQI (robust to outliers)
        aqi_std=('aqi', 'std'),                # Standard deviation (variability)
        days_reported=('aqi', 'count'),        # Number of days with data
        num_sites_reporting_mean=('number_of_sites_reporting', 'mean')
    ).reset_index()

    # Calculate week_start (6 days before week_end)
    weekly['week_start'] = pd.to_datetime(weekly['week_end']) - pd.Timedelta(days=6)

    # Calculate coverage ratio (data completeness)
    # Ideal value is 1.0 (all 7 days reported)
    # Values < 0.6 may indicate incomplete data
    weekly['coverage_ratio'] = weekly['days_reported'] / 7.0

    # Add MMWR year and week for merging with weather data
    weekly['mmwr_year'] = weekly['week_start'].dt.year
    weekly['mmwr_week'] = weekly['week_start'].dt.isocalendar().week

    # Reorder columns for clarity
    column_order = [
        'week_start', 'week_end', 'mmwr_year', 'mmwr_week',
        'aqi_mean', 'aqi_max', 'aqi_median', 'aqi_std',
        'days_reported', 'coverage_ratio', 'num_sites_reporting_mean'
    ]
    weekly = weekly[column_order]

    # Data quality summary
    print(f"\nWeekly aggregation summary:")
    print(f"  Total weeks: {len(weekly)}")
    print(f"  Weeks with full coverage (7 days): {(weekly['coverage_ratio'] == 1.0).sum()}")
    print(f"  Weeks with partial coverage (<7 days): {(weekly['coverage_ratio'] < 1.0).sum()}")
    print(f"  Minimum coverage ratio: {weekly['coverage_ratio'].min():.2f}")
    print(f"  Mean AQI across all weeks: {weekly['aqi_mean'].mean():.2f}")
    print(f"  Max AQI observed: {weekly['aqi_max'].max():.0f}")

    return weekly


def save_chicago_daily(epa_chicago, output_path="data/interim/epa_chicago_daily.csv"):
    """
    Save the filtered Chicago daily AQI data to interim directory.

    Args:
        epa_chicago (pd.DataFrame): Chicago daily AQI data
        output_path (str): Path to save the interim file
    """
    # Ensure interim directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    epa_chicago.to_csv(output_path, index=False)
    print(f"\nSaved Chicago daily data to: {output_path}")
    print(f"File size: {Path(output_path).stat().st_size / 1024:.2f} KB")


def save_weekly_epa(epa_weekly, output_path="data/interim/epa_chicago_weekly_mmwk.csv"):
    """
    Save weekly aggregated EPA data to interim directory.

    Args:
        epa_weekly (pd.DataFrame): Weekly aggregated EPA data
        output_path (str): Path to save the file
    """
    # Ensure directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    epa_weekly.to_csv(output_path, index=False)
    print(f"\nSaved weekly EPA data to: {output_path}")
