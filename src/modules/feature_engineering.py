"""
Feature Engineering Module

This module handles creating engineered features for time series modeling of
respiratory health data. It provides functions for:
1. Creating lag features (previous weeks' values)
2. Creating rolling window features (multi-week averages)
3. Creating temporal features (month, season, year)
4. Creating categorical features (AQI categories)

Author: Hasnaat Khalid
"""

import pandas as pd


def create_lag_features(merged, group_cols, value_col, lags=[1, 2, 3]):
    """
    Create lagged features for time series modeling.

    Lag features capture temporal patterns (e.g., AQI from previous weeks
    may influence current week's respiratory cases).

    Args:
        merged (pd.DataFrame): Merged dataset
        group_cols (list): Columns to group by (e.g., visit_type, respiratory_category)
        value_col (str): Column to create lags for
        lags (list): List of lag periods (e.g., [1, 2, 3] for 1-3 weeks back)

    Returns:
        pd.DataFrame: Dataset with lag features added
    """
    print(f"\nCreating lag features for {value_col}...")

    for lag in lags:
        lag_col_name = f"{value_col}_lag_{lag}"
        merged[lag_col_name] = merged.groupby(group_cols)[value_col].shift(lag)
        print(f"  Created: {lag_col_name}")

    return merged


def create_rolling_features(merged, group_cols, value_col, windows=[4, 8]):
    """
    Create rolling window features for time series modeling.

    Rolling features capture longer-term trends (e.g., 4-week average AQI
    may better predict respiratory burden than single week).

    Args:
        merged (pd.DataFrame): Merged dataset
        group_cols (list): Columns to group by
        value_col (str): Column to create rolling features for
        windows (list): List of window sizes (e.g., [4, 8] for 4-week and 8-week)

    Returns:
        pd.DataFrame: Dataset with rolling features added
    """
    print(f"\nCreating rolling window features for {value_col}...")

    for window in windows:
        roll_col_name = f"{value_col}_roll_mean_{window}w"
        merged[roll_col_name] = (
            merged.groupby(group_cols)[value_col]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        print(f"  Created: {roll_col_name}")

    return merged


def create_temporal_features(merged):
    """
    Create temporal features (month, season, year) for seasonality modeling.

    Respiratory illnesses show strong seasonal patterns:
    - Winter: Higher influenza and RSV
    - Summer: Often lower respiratory illness
    - Air quality also varies by season

    Args:
        merged (pd.DataFrame): Merged dataset

    Returns:
        pd.DataFrame: Dataset with temporal features added
    """
    print("\nCreating temporal features...")

    # Extract month (1-12)
    merged['month'] = merged['week_start'].dt.month

    # Extract year
    merged['year'] = merged['week_start'].dt.year

    # Create season (meteorological seasons)
    # Winter: 12, 1, 2 | Spring: 3, 4, 5 | Summer: 6, 7, 8 | Fall: 9, 10, 11
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'

    merged['season_derived'] = merged['month'].apply(get_season)

    # Create week of year (1-53)
    merged['week_of_year'] = merged['week_start'].dt.isocalendar().week

    print("  Created: month, year, season_derived, week_of_year")

    return merged


def categorize_aqi(aqi):
    """
    Categorize AQI value into EPA standard categories.

    AQI Categories (EPA standards):
    - 0-50: Good
    - 51-100: Moderate
    - 101-150: Unhealthy for Sensitive Groups
    - 151-200: Unhealthy
    - 201-300: Very Unhealthy
    - 301+: Hazardous

    Args:
        aqi (float): AQI value

    Returns:
        str: AQI category
    """
    if pd.isna(aqi):
        return 'Unknown'
    elif aqi <= 50:
        return 'Good'
    elif aqi <= 100:
        return 'Moderate'
    elif aqi <= 150:
        return 'Unhealthy_Sensitive'
    elif aqi <= 200:
        return 'Unhealthy'
    elif aqi <= 300:
        return 'Very_Unhealthy'
    else:
        return 'Hazardous'


def engineer_features(merged):
    """
    Master function to create all engineered features.

    Features created:
    1. Lag features: Previous weeks' values (AQI, respiratory percent)
    2. Rolling features: Multi-week averages
    3. Temporal features: Month, season, year
    4. Interaction features: AQI categories combined with season

    Args:
        merged (pd.DataFrame): Merged EPA-ESSENCE data

    Returns:
        pd.DataFrame: Dataset with all engineered features
    """
    print("\n" + "=" * 80)
    print("STEP 7: Feature Engineering")
    print("=" * 80)

    # Define grouping columns (to create lags/rolling within each category)
    group_cols = ['visit_type', 'respiratory_category']

    # Create lag features for AQI
    merged = create_lag_features(
        merged,
        group_cols,
        'aqi_mean',
        lags=[1, 2, 3, 4]
    )

    # Create lag features for respiratory percent (autocorrelation)
    merged = create_lag_features(
        merged,
        group_cols,
        'respiratory_percent',
        lags=[1, 2]
    )

    # Create rolling window features for AQI
    merged = create_rolling_features(
        merged,
        group_cols,
        'aqi_mean',
        windows=[4, 8]
    )

    # Create temporal features
    merged = create_temporal_features(merged)

    # Create AQI category flags (based on EPA standards)
    merged['aqi_category'] = merged['aqi_mean'].apply(categorize_aqi)
    print("\nCreated: aqi_category")

    # Flag for missing EPA data (useful for model to know data quality)
    merged['is_missing_aqi'] = merged['aqi_mean'].isna().astype(int)
    print("Created: is_missing_aqi flag")

    return merged
