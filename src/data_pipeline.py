"""
Data Pipeline for Chicago Respiratory Cases, Air Quality, and Weather Integration

This script orchestrates the data processing from multiple sources:
1. EPA AQS (Air Quality System) - Daily AQI by CBSA (2015-2025)
2. NOAA Climate Daily - Daily weather observations for Chicago (2015-2025)
3. ESSENCE - Weekly syndromic respiratory surveillance data (Chicago)

This main script imports and uses modular components from src/modules/:
- epa_processor: EPA AQS data loading and processing
- weather_processor: NOAA weather data loading and processing
- essence_processor: ESSENCE respiratory data processing
- data_merger: Merging logic for all data sources
- feature_engineering: Creating lag, rolling, and temporal features
- data_validator: Data quality validation checks


Output:
- Interim files:
    epa_chicago_daily.csv
    epa_chicago_weekly_mmwk.csv
    weather_chicago_weekly_mmwk.csv
- Final processed:
    final_climate_aqi_health.parquet (primary)
    final_climate_aqi_health.csv (backup)

Author: Hasnaat Khalid
"""

import warnings
warnings.filterwarnings('ignore')

# Import modular components
from modules.epa_processor import (
    load_and_merge_epa_aqs,
    filter_chicago_cbsa,
    aggregate_to_weekly_mmwr,
    save_chicago_daily,
    save_weekly_epa
)
from modules.weather_processor import (
    load_and_clean_weather_data,
    aggregate_weather_to_weekly_mmwr,
    save_weekly_weather
)
from modules.essence_processor import (
    load_and_clean_essence,
    aggregate_essence_by_week
)
from modules.data_merger import (
    merge_epa_essence_weather,
    save_final_dataset
)
from modules.feature_engineering import engineer_features
from modules.data_validator import validate_data


# ============================================================================
# MAIN PIPELINE EXECUTION
# ============================================================================

def main():
    """
    Main pipeline execution function.

    Orchestrates the entire data pipeline from raw data to final processed dataset
    using modular components.
    """
    print("\n")
    print("=" * 80)
    print("CHICAGO AIR QUALITY, WEATHER & RESPIRATORY HEALTH DATA PIPELINE")
    print("=" * 80)
    print("Integrating EPA AQS, NOAA Climate, and ESSENCE data for ML modeling")
    print("=" * 80)

    # STEP 1: Load and merge EPA AQS yearly data
    epa_merged = load_and_merge_epa_aqs(data_dir="data/raw/epa_aqs/")

    # STEP 2: Filter for Chicago CBSA
    epa_chicago = filter_chicago_cbsa(epa_merged, cbsa_code=16980)
    save_chicago_daily(epa_chicago, output_path="data/interim/epa_chicago_daily.csv")

    # STEP 3: Aggregate to weekly (MMWR weeks)
    epa_weekly = aggregate_to_weekly_mmwr(epa_chicago)
    save_weekly_epa(epa_weekly, output_path="data/interim/epa_chicago_weekly_mmwk.csv")

    # STEP 3B: Load and process NOAA weather data
    weather_daily = load_and_clean_weather_data(
        weather_path="data/raw/noaa_climate_daily/chicago_climate_daily.csv"
    )

    # STEP 3C: Aggregate weather to weekly (MMWR weeks)
    weather_weekly = aggregate_weather_to_weekly_mmwr(weather_daily)
    save_weekly_weather(weather_weekly, output_path="data/interim/weather_chicago_weekly_mmwk.csv")

    # STEP 4: Load and clean ESSENCE weekly data
    essence_cleaned = load_and_clean_essence(
        essence_path="data/raw/essence_weekly/essence_chicago_raw.csv"
    )

    # STEP 5: Aggregate ESSENCE by week
    essence_agg = aggregate_essence_by_week(essence_cleaned)

    # STEP 6: Merge EPA, ESSENCE, and Weather data
    merged = merge_epa_essence_weather(epa_weekly, essence_agg, weather_weekly)

    # STEP 6B: Remove rows with missing AQI
    rows_before = len(merged)
    merged = merged[merged['aqi_mean'].notna()].copy()
    rows_removed = rows_before - len(merged)
    print(f"\nRemoved {rows_removed:,} rows with missing AQI values")
    print(f"Remaining rows: {len(merged):,}")

    # STEP 7: Feature engineering
    merged_features = engineer_features(merged)

    # STEP 8: Validate data
    validate_data(merged_features)

    # STEP 9: Save final dataset with weather data
    save_final_dataset(merged_features, output_path="data/processed/final_climate_aqi_health.parquet")

    print("\n" + "=" * 80)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
