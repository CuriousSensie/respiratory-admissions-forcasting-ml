"""
NOAA Weather Data Processing Module

This module handles loading, cleaning, and aggregating NOAA Climate Daily weather data.
It provides functions to:
1. Load and clean daily Chicago weather observations
2. Aggregate daily weather data to weekly (MMWR weeks)

Author: Hasnaat Khalid
"""

import pandas as pd
from pathlib import Path


def load_and_clean_weather_data(weather_path="data/raw/noaa_climate_daily/chicago_climate_daily.csv"):
    """
    Load and clean daily Chicago weather data from NOAA Climate Daily dataset.

    Data contains daily weather observations including:
    - Temperature: TAVG, TMAX, TMIN (average, maximum, minimum)
    - Precipitation: PRCP (daily precipitation)
    - Snow: SNOW (snowfall), SNWD (snow depth)
    - Wind: AWND (average wind speed), WDF2, WDF5, WSF2, WSF5
    - Weather Events: WT01-WT09 (binary flags for fog, rain, snow, etc.)

    Cleaning steps:
    1. Load weather CSV file
    2. Parse DATE column to datetime
    3. Filter for Chicago station (USW00094892)
    4. Drop all *_ATTRIBUTES columns (we don't need the metadata)
    5. Convert numerical columns to proper numeric type

    Args:
        weather_path (str): Path to daily weather CSV file

    Returns:
        pd.DataFrame: Cleaned daily weather data for Chicago
    """
    print("\n" + "=" * 80)
    print("STEP 2B: Loading and cleaning NOAA daily weather data")
    print("=" * 80)

    # Load weather data
    weather = pd.read_csv(weather_path)
    print(f"Raw weather rows: {len(weather):,}")

    # Standardize column names
    weather.columns = weather.columns.str.strip().str.upper()

    # Parse DATE column
    weather['DATE'] = pd.to_datetime(weather['DATE'])
    print(f"Date range: {weather['DATE'].min()} to {weather['DATE'].max()}")

    # Filter for Chicago station (USW00094892)
    if 'STATION' in weather.columns:
        chicago_station = 'USW00094892'
        weather = weather[weather['STATION'] == chicago_station].copy()
        print(f"Rows after filtering for Chicago station ({chicago_station}): {len(weather):,}")

    # Drop all *_ATTRIBUTES columns
    attribute_cols = [col for col in weather.columns if col.endswith('_ATTRIBUTES')]
    weather = weather.drop(columns=attribute_cols)
    print(f"Dropped {len(attribute_cols)} attribute columns")

    # Convert numerical columns to numeric type
    # Temperature columns
    temp_cols = ['TAVG', 'TMAX', 'TMIN']
    for col in temp_cols:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors='coerce')

    # Precipitation and snow columns
    precip_cols = ['PRCP', 'SNOW', 'SNWD']
    for col in precip_cols:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors='coerce')

    # Wind columns
    wind_cols = ['AWND', 'WDF2', 'WDF5', 'WSF2', 'WSF5']
    for col in wind_cols:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors='coerce')

    # Weather event columns (WT01-WT09)
    wt_cols = [col for col in weather.columns if col.startswith('WT')]
    for col in wt_cols:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors='coerce')

    print(f"\nCleaned weather data:")
    print(f"  Total rows: {len(weather):,}")
    print(f"  Columns: {len(weather.columns)}")
    print(f"  Available weather event columns: {wt_cols}")

    return weather


def aggregate_weather_to_weekly_mmwr(weather_daily):
    """
    Aggregate daily weather data to weekly (MMWR weeks) to match AQI and health data.

    Uses the same MMWR week convention as EPA AQI aggregation:
    - Week-ending Saturday (W-SAT)
    - Aligns with CDC MMWR weeks and ESSENCE data

    Aggregations:
    1. Numerical aggregations:
       - TMAX, TMIN, TAVG → weekly mean
       - PRCP (precipitation) → weekly sum
       - SNOW → weekly sum
       - SNWD (snow depth) → weekly max
       - AWND, WDF2, WDF5, WSF2, WSF5 → weekly mean

    2. Weather event indicators (WT01-WT09):
       - Convert to boolean (1 if event occurred any day, 0 otherwise)
       - Aggregate using weekly max

    Args:
        weather_daily (pd.DataFrame): Daily weather data

    Returns:
        pd.DataFrame: Weekly aggregated weather data with MMWR weeks
    """
    print("\n" + "=" * 80)
    print("STEP 2C: Aggregating daily weather to weekly (MMWR weeks)")
    print("=" * 80)

    # Add MMWR week columns using same logic as EPA AQI
    # Week-ending Saturday
    weather_daily['week_end'] = (
        weather_daily['DATE']
        .dt.to_period('W-SAT')
        .apply(lambda r: r.end_time.date())
    )

    # Calculate week_start (6 days before week_end)
    weather_daily['week_start'] = pd.to_datetime(weather_daily['week_end']) - pd.Timedelta(days=6)

    # Add MMWR year and week for merging
    weather_daily['mmwr_year'] = weather_daily['week_start'].dt.year
    weather_daily['mmwr_week'] = weather_daily['week_start'].dt.isocalendar().week

    print(f"Date range: {weather_daily['DATE'].min()} to {weather_daily['DATE'].max()}")
    print(f"Number of unique weeks: {weather_daily['week_end'].nunique()}")

    # Prepare aggregation dictionary
    agg_dict = {}

    # Temperature aggregations (weekly mean)
    for col in ['TAVG', 'TMAX', 'TMIN']:
        if col in weather_daily.columns:
            agg_dict[f'{col.lower()}_mean'] = (col, 'mean')

    # Precipitation (weekly sum)
    if 'PRCP' in weather_daily.columns:
        agg_dict['prcp_sum'] = ('PRCP', 'sum')

    # Wind speed and direction (weekly mean)
    wind_mapping = {
        'AWND': 'wind_speed_mean',
        'WDF2': 'wind_dir_2min_mean',
        'WDF5': 'wind_dir_5sec_mean',
        'WSF2': 'wind_speed_2min_mean',
        'WSF5': 'wind_speed_5sec_mean'
    }
    for col, new_name in wind_mapping.items():
        if col in weather_daily.columns:
            agg_dict[new_name] = (col, 'mean')

    # Perform aggregation
    weather_weekly = weather_daily.groupby(['mmwr_year', 'mmwr_week', 'week_start', 'week_end']).agg(
        **agg_dict
    ).reset_index()

    # Convert week_start and week_end to datetime for consistency
    weather_weekly['week_start'] = pd.to_datetime(weather_weekly['week_start'])
    weather_weekly['week_end'] = pd.to_datetime(weather_weekly['week_end'])

    # Compute tavg_mean from tmax_mean and tmin_mean when TAVG is missing
    # This handles cases where TAVG column is empty in the source data
    if 'tavg_mean' in weather_weekly.columns and 'tmax_mean' in weather_weekly.columns and 'tmin_mean' in weather_weekly.columns:
        # Calculate average of TMAX and TMIN where TAVG is null
        tavg_missing = weather_weekly['tavg_mean'].isna()
        weather_weekly.loc[tavg_missing, 'tavg_mean'] = (
            weather_weekly.loc[tavg_missing, 'tmax_mean'] +
            weather_weekly.loc[tavg_missing, 'tmin_mean']
        ) / 2.0
        print(f"\nComputed tavg_mean from tmax_mean and tmin_mean for {tavg_missing.sum()} weeks with missing TAVG")

    print(f"\nWeekly weather aggregation summary:")
    print(f"  Total weeks: {len(weather_weekly)}")
    print(f"  Date range: {weather_weekly['week_start'].min()} to {weather_weekly['week_end'].max()}")
    print(f"  Columns created: {len(weather_weekly.columns)}")

    # Show sample statistics
    if 'tavg_mean' in weather_weekly.columns:
        print(f"\n  Temperature statistics:")
        print(f"    Mean TAVG: {weather_weekly['tavg_mean'].mean():.1f}°F")
        print(f"    Mean TMAX: {weather_weekly['tmax_mean'].mean():.1f}°F")
        print(f"    Mean TMIN: {weather_weekly['tmin_mean'].mean():.1f}°F")

    if 'prcp_sum' in weather_weekly.columns:
        print(f"\n  Precipitation statistics:")
        print(f"    Mean weekly precipitation: {weather_weekly['prcp_sum'].mean():.2f} inches")
        print(f"    Max weekly precipitation: {weather_weekly['prcp_sum'].max():.2f} inches")

    return weather_weekly


def save_weekly_weather(weather_weekly, output_path="data/interim/weather_chicago_weekly_mmwk.csv"):
    """
    Save weekly aggregated weather data to interim directory.

    Args:
        weather_weekly (pd.DataFrame): Weekly aggregated weather data
        output_path (str): Path to save the file
    """
    # Ensure directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save to CSV
    weather_weekly.to_csv(output_path, index=False)
    print(f"\nSaved weekly weather data to: {output_path}")
