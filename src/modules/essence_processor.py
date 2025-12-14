"""
ESSENCE Respiratory Data Processing Module

This module handles loading, cleaning, and aggregating ESSENCE syndromic respiratory
surveillance data for Chicago.

It provides functions to:
1. Load and clean weekly respiratory illness metrics
2. Filter for relevant respiratory categories and visit types
3. Aggregate data by week for city-level metrics

Author: Hasnaat Khalid
"""

import pandas as pd
from pathlib import Path


def load_and_clean_essence(essence_path="data/raw/essence_weekly/essence_chicago_raw.csv"):
    """
    Load and clean ESSENCE weekly syndromic respiratory surveillance data.

    ESSENCE Data Structure:
    - Contains weekly respiratory illness metrics for Chicago
    - Multiple respiratory categories: COVID-19, Influenza, RSV, Broad Acute Respiratory, ILI
    - Multiple visit types: ED Visits, Admissions, Outpatient
    - Demographic breakdowns: Age groups, Race/Ethnicity
    - Percent values represent % of total visits in each category

    Cleaning steps:
    1. Standardize column names (lowercase, underscores)
    2. Parse date columns (week_start, week_end)
    3. Parse percent column (remove % sign, convert to decimal)
    4. Filter for relevant respiratory categories
    5. Filter for relevant visit types (ED Visits, Admissions)
    6. Aggregate across demographic groups for city-level metrics

    Args:
        essence_path (str): Path to raw ESSENCE CSV file

    Returns:
        pd.DataFrame: Cleaned ESSENCE weekly data
    """
    print("\n" + "=" * 80)
    print("STEP 4: Loading and cleaning ESSENCE weekly respiratory data")
    print("=" * 80)

    # Load ESSENCE data
    essence = pd.read_csv(essence_path)
    print(f"Raw ESSENCE rows: {len(essence):,}")

    # Standardize column names
    essence.columns = essence.columns.str.lower().str.replace(' ', '_')

    # Parse date columns
    essence['week_start'] = pd.to_datetime(essence['week_start'])
    essence['week_end'] = pd.to_datetime(essence['week_end'])

    # Parse percent column (remove % sign and convert to decimal)
    # Example: "2.19%" -> 0.0219
    essence['percent'] = (
        essence['percent']
        .astype(str)
        .str.replace('%', '')
        .astype(float) / 100.0
    )

    print(f"\nRespiratory categories in data:")
    print(essence['respiratory_category'].value_counts())

    print(f"\nVisit types in data:")
    print(essence['visit_type'].value_counts())

    print(f"\nDemographic categories in data:")
    print(essence['demographic_category'].value_counts())

    # Filter for relevant respiratory categories
    # Focus on major respiratory illnesses that may be affected by air quality
    relevant_categories = [
        'Broad Acute Respiratory',
        'Influenza',
        'RSV',
        'COVID-19',
        'ILI'
    ]
    essence_filtered = essence[
        essence['respiratory_category'].isin(relevant_categories)
    ].copy()
    print(f"\nRows after filtering respiratory categories: {len(essence_filtered):,}")

    # Filter for relevant visit types (ED Visits and Admissions)
    # These are more severe outcomes likely to be influenced by air quality
    essence_filtered = essence_filtered[
        essence_filtered['visit_type'].isin(['ED Visits', 'Admissions'])
    ]
    print(f"Rows after filtering visit types: {len(essence_filtered):,}")

    return essence_filtered


def aggregate_essence_by_week(essence_filtered):
    """
    Aggregate ESSENCE data by week to create city-level respiratory metrics.

    Since data is split by:
    - Respiratory category (COVID-19, Influenza, RSV, etc.)
    - Visit type (ED Visits, Admissions)
    - Demographics (Age groups, Race/Ethnicity)

    We aggregate to create summary metrics per week:
    - Total respiratory percent across all categories and demographics
    - Separate metrics by visit type
    - Separate metrics by respiratory category

    Args:
        essence_filtered (pd.DataFrame): Filtered ESSENCE data

    Returns:
        pd.DataFrame: Aggregated weekly respiratory metrics
    """
    print("\n" + "=" * 80)
    print("STEP 5: Aggregating ESSENCE data by week")
    print("=" * 80)

    # Aggregate by week, visit type, and respiratory category
    # Sum percent across demographic groups (approximation of total burden)
    essence_agg = essence_filtered.groupby([
        'week_start',
        'week_end',
        'visit_type',
        'respiratory_category'
    ]).agg(
        respiratory_percent=('percent', 'sum'),  # Sum across demographics
        record_count=('percent', 'count')         # Number of demographic records
    ).reset_index()

    # Add MMWR year and week for merging with weather and AQI data
    essence_agg['mmwr_year'] = essence_agg['week_start'].dt.year
    essence_agg['mmwr_week'] = essence_agg['week_start'].dt.isocalendar().week

    print(f"Aggregated to {len(essence_agg):,} week-visit-category combinations")
    print(f"Date range: {essence_agg['week_start'].min()} to {essence_agg['week_end'].max()}")
    print(f"Unique weeks: {essence_agg['week_start'].nunique()}")

    return essence_agg
