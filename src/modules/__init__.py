"""
Data Pipeline Modules for Chicago Respiratory Cases, Air Quality, and Weather Integration

This package contains modular components for processing and integrating:
- EPA AQS (Air Quality System) data
- NOAA Climate Daily weather data
- ESSENCE syndromic respiratory surveillance data

Author: Hasnaat Khalid
"""

from .epa_processor import load_and_merge_epa_aqs, filter_chicago_cbsa, aggregate_to_weekly_mmwr
from .weather_processor import load_and_clean_weather_data, aggregate_weather_to_weekly_mmwr
from .essence_processor import load_and_clean_essence, aggregate_essence_by_week
from .data_merger import merge_epa_essence_weather
from .feature_engineering import engineer_features
from .data_validator import validate_data

__all__ = [
    'load_and_merge_epa_aqs',
    'filter_chicago_cbsa',
    'aggregate_to_weekly_mmwr',
    'load_and_clean_weather_data',
    'aggregate_weather_to_weekly_mmwr',
    'load_and_clean_essence',
    'aggregate_essence_by_week',
    'merge_epa_essence_weather',
    'engineer_features',
    'validate_data'
]
