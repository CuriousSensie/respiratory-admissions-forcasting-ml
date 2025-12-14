"""
Data Validation Module

This module provides data quality validation functions for the final integrated dataset.
It performs various checks to ensure data integrity and quality, including:
1. Week duration validation
2. Value range checks
3. Duplicate detection
4. Date continuity analysis
5. Correlation sanity checks

Author: Hasnaat Khalid
"""

import pandas as pd


def validate_data(merged):
    """
    Perform data quality validation checks on the final dataset.

    Checks:
    1. Week duration (week_end - week_start should be 6 days)
    2. Respiratory percent in valid range (0-1 for decimal, 0-100 for percent)
    3. No duplicate week-category combinations
    4. Date continuity (check for large gaps)
    5. Correlation sanity check (AQI vs respiratory percent)

    Args:
        merged (pd.DataFrame): Final merged dataset
    """
    print("\n" + "=" * 80)
    print("STEP 8: Data Validation and Quality Checks")
    print("=" * 80)

    # Check 1: Week duration
    week_duration = (merged['week_end'] - merged['week_start']).dt.days
    assert all(week_duration == 6), "ERROR: Not all weeks are 6 days duration!"
    print("✓ Check 1 PASSED: All weeks are 6-day periods (Sunday-Saturday)")

    # Check 2: Respiratory percent range
    valid_percent = merged['respiratory_percent'].between(0, 1, inclusive='both')
    if not all(valid_percent):
        print(f"⚠ WARNING: {(~valid_percent).sum()} rows have respiratory_percent outside [0, 1]")
    else:
        print("✓ Check 2 PASSED: All respiratory_percent values in valid range [0, 1]")

    # Check 3: No duplicates
    dup_check = merged.duplicated(subset=['week_start', 'week_end', 'visit_type', 'respiratory_category'])
    if dup_check.any():
        print(f"⚠ WARNING: {dup_check.sum()} duplicate week-category combinations found!")
    else:
        print("✓ Check 3 PASSED: No duplicate week-category combinations")

    # Check 4: Date continuity
    unique_weeks = sorted(merged['week_start'].unique())
    week_gaps = []
    for i in range(1, len(unique_weeks)):
        gap = (unique_weeks[i] - unique_weeks[i-1]).days
        if gap > 14:  # More than 2 weeks gap
            week_gaps.append((unique_weeks[i-1], unique_weeks[i], gap))

    if week_gaps:
        print(f"⚠ WARNING: Found {len(week_gaps)} gaps > 2 weeks:")
        for start, end, gap in week_gaps[:5]:  # Show first 5
            print(f"    {start} to {end}: {gap} days")
    else:
        print("✓ Check 4 PASSED: No large gaps (>2 weeks) in weekly data")

    # Check 5: Correlation sanity check
    # We expect small positive correlation between AQI and respiratory cases 
    # (but since the effects are delayed in most cases, so this is not a clear 
    # factor and will need further investigation.)
    valid_data = merged[merged['aqi_mean'].notna() & merged['respiratory_percent'].notna()]
    if len(valid_data) > 0:
        correlation_aqi = valid_data['aqi_mean'].corr(valid_data['respiratory_percent'])
        print(f"\n✓ Check 5a: Correlation between AQI and respiratory_percent: {correlation_aqi:.4f}")
        
        if 'tavg_mean' in valid_data.columns:
            correlation_temp = valid_data['tavg_mean'].corr(valid_data['respiratory_percent'])
            print(f"✓ Check 5b: Correlation between Temp and respiratory_percent: {correlation_temp:.4f}")

    # Summary statistics
    print("\n" + "=" * 80)
    print("FINAL DATASET SUMMARY")
    print("=" * 80)
    print(f"Total rows: {len(merged):,}")
    print(f"Date range: {merged['week_start'].min()} to {merged['week_end'].max()}")
    print(f"Unique weeks: {merged['week_start'].nunique()}")
    print(f"Respiratory categories: {merged['respiratory_category'].nunique()}")
    print(f"Visit types: {merged['visit_type'].nunique()}")

    print(f"\nMissing data summary:")
    missing_summary = merged[['aqi_mean', 'aqi_max', 'respiratory_percent', 'coverage_ratio']].isna().sum()
    print(missing_summary)

    print(f"\nAQI statistics:")
    print(merged['aqi_mean'].describe())

    print(f"\nRespiratory percent statistics:")
    print(merged['respiratory_percent'].describe())
