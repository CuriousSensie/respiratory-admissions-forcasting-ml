# Respiratory Admissions Forecasting System

## Abstract

This project develops a predictive analytics system for forecasting weekly respiratory-related emergency department visit proportions in Chicago using environmental and epidemiological data. The system integrates climate data (temperature, precipitation, wind), air quality measurements (AQI), and historical respiratory health trends to generate forecasts using statistical time-series modeling (SARIMAX). The final model achieves an R² of 0.9483 with MAE of 0.0686, demonstrating strong predictive capability while maintaining interpretability for public health applications.

---

## Overview

**Objective:** Forecast weekly respiratory ED visit proportions in Chicago based on:
- Climate variables (NOAA)
- Air Quality Index measurements (EPA)
- Epidemiological signals (Chicago Open Data Portal)

**Selected Model:** SARIMAX (Seasonal AutoRegressive Integrated Moving Average with eXogenous variables)

**Key Features:**
- Time-series forecasting with native seasonality modeling
- Environmental driver integration (temperature, AQI, precipitation)
- Native uncertainty quantification with prediction intervals
- Interactive Streamlit dashboard for scenario analysis
- Comprehensive model comparison (Ridge, ElasticNet, LightGBM, Random Forest)

**Performance (Test Set):**
- MAE: 0.0686
- RMSE: 0.1591
- R²: 0.9483
- MAPE: 88.1%

---

## Repository Structure

```
RespPredictor/
├── data/
│   ├── raw/                    # Original data sources
│   │   ├── epa_aqs/           # EPA air quality data (2015-2025)
│   │   ├── essence_weekly/    # Respiratory ED visit data
│   │   └── noaa_climate_daily/# NOAA climate data
│   ├── interim/               # Intermediate processed data
│   └── processed/             # Final cleaned datasets
│       └── final_climate_aqi_health.csv
├── src/
│   ├── data_pipeline.py       # Data processing pipeline
│   └── modules/               # Processing and integration modules
│       ├── epa_processor.py
│       ├── weather_processor.py
│       ├── essence_processor.py
│       ├── data_merger.py
│       ├── feature_engineering.py
│       └── data_validator.py
├── notebooks/
│   ├── eda.ipynb             # Exploratory data analysis
│   └── model.ipynb           # Model training & evaluation
├── results/
│   ├── models/               # Trained models & artifacts (not published on git since size is large)
│   ├── eda_figs/             # EDA visualizations
│   └── model_comparison_results.csv
├── dashboard.py              # Streamlit web application
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Git
- pip or conda

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/CuriousSensie/respiratory-admissions-forcasting-ml.git
cd respiratory-admissions-forcasting-ml
```

2. **Create and activate virtual environment**
```bash
# Using venv
python -m venv env
env\Scripts\activate

```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Reproducing Results

Run the Complete Pipeline

```bash
# Run data processing pipeline
python src/data_pipeline.py

# Run EDA (Jupyter Notebook)
jupyter notebook notebooks/eda.ipynb

# Run model training (Jupyter Notebook)
jupyter notebook notebooks/model.ipynb

# this should create the .pkl files for the models which you can then use 

# Run the dashboard
streamlit run dashboard.py
```

The dashboard will load:
- Trained SARIMAX model from `results/models/sarimax_model.pkl`
- Feature scaler and metadata
- Test predictions and visualizations

---

## Dashboard

**Features:**
- **Overview Tab:** Project summary, data sources, key findings
- **Forecasting Tab:** Interactive scenario analysis with custom inputs
- **Research & Analysis Tab:** Model comparison, feature importance, methodology, references.

## Model Training

To retrain models from scratch:

1. Open `notebooks/model.ipynb`
2. Execute all cells sequentially
3. Models will be saved to `results/models/`
4. Results will be saved to `results/`

The notebook trains and compares:
- Ridge Regression (baseline)
- ElasticNet (baseline)
- LightGBM (gradient boosting)
- LightGBM-DART (with dropout)
- Random Forest
- SARIMAX (selected model)

---

## Data Sources

| Source | Description | Coverage |
|--------|-------------|----------|
| **Chicago Open Data Portal** | Respiratory ED visits (ILI, COVID-19, RSV, Influenza) | 2015-2025 |
| **NOAA** | Climate data (temperature, precipitation, wind, snow) | 2015-2025 |
| **EPA AQS** | Air Quality Index (daily mean/max) | 2015-2025 |

---

## Model Selection Rationale

**Why SARIMAX?**

Despite competitive performance from tree-based models (Random Forest: R² = 0.959), SARIMAX was selected because:

1. **Explicit Time-Series Structure:** Models trend, seasonality, and autocorrelation explicitly
2. **Environmental Integration:** Clear attribution of climate/AQI impacts via exogenous regressors
3. **Native Uncertainty:** Statistical prediction intervals for risk communication
4. **Interpretability:** Essential for academic/public health contexts
5. **Data Efficiency:** Robust with limited observations (~4,000 weeks)

---

## Key Findings

 **Strong seasonal patterns** in respiratory visits (peaks in winter/early spring)  
 **Temperature and AQI** significantly impact respiratory health outcomes  
 **Lag features** (previous week's respiratory %) are the strongest predictors  
 **Environmental factors** improve forecast accuracy by 15-20% over naive baselines  
 **SARIMAX balances** accuracy, interpretability, and uncertainty quantification

---

## Limitations & Future Work

**Limitations:**
- Single geographic region (Chicago) - generalization uncertain
- Limited to weekly aggregation - daily predictions not supported
- ~4,000 observations - more data could improve ML model performance
- Exogenous variables assumed available at forecast time

**Future Directions:**
- Multi-region modeling with hierarchical time series
- Integration of real-time data feeds (APIs)
- Ensemble methods combining SARIMAX + LightGBM
- Sub-population analysis (age groups, comorbidities)
- Extended forecast horizons (2-4 weeks ahead)

---

## Academic Context

**IMPORTANT:** This is an academic research project for educational purposes only.  
**DO NOT** use for real-world medical, public health, or policy decisions without proper validation.

---

## Acknowledgments

- Chicago Department of Public Health (Open Data Portal)
- NOAA National Centers for Environmental Information
- EPA Air Quality System
- Streamlit framework for interactive visualization
