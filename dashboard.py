"""
Respiratory Admissions Forecasting MVP
A Streamlit web application for predicting weekly respiratory-related visit proportions
based on climate, AQI, and epidemiological signals using SARIMAX modeling.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import joblib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


# Page configuration
st.set_page_config(
    page_title="Respiratory Admissions Forecasting",
    page_icon="■",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Import professional font and icons */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css');

    /* Global styles */
    * {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        font-size: 2.2rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }

    .main-subheader {
        font-size: 1rem;
        font-weight: 400;
        color: #64748b;
        margin-bottom: 2rem;
    }

    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #334155;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.5rem;
    }

    /* Alert boxes */
    .alert-box {
        border-radius: 8px;
        padding: 1.2rem;
        margin: 1.5rem 0;
        border-left: 4px solid;
    }

    .alert-warning {
        background-color: #fefce8;
        border-left-color: #facc15;
        color: #713f12;
    }

    .alert-success {
        background-color: #f0fdf4;
        border-left-color: #22c55e;
        color: #14532d;
    }

    .alert-info {
        background-color: #f8fafc;
        border-left-color: #64748b;
        color: #1e293b;
    }

    .alert-error {
        background-color: #fef2f2;
        border-left-color: #ef4444;
        color: #7f1d1d;
    }

    /* KPI Cards - Monotone Design */
    .kpi-container {
        display: flex;
        gap: 1rem;
        margin: 1.5rem 0;
    }

    .kpi-card {
        background: linear-gradient(135deg, #334155 0%, #475569 100%);
        border-radius: 12px;
        padding: 1.5rem;
        color: white;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        flex: 1;
        transition: all 0.3s ease;
        border: 1px solid #475569;
    }

    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    .kpi-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        line-height: 1;
    }

    .kpi-label {
        font-size: 0.85rem;
        font-weight: 500;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .kpi-icon {
        font-size: 1.5rem;
        opacity: 0.7;
        margin-bottom: 0.5rem;
    }

    /* Sidebar styling */
    .sidebar .sidebar-content {
        background-color: #f8fafc;
    }

    /* Status indicators */
    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 10px;
    }

    .status-success {
        background-color: #22c55e;
    }

    .status-warning {
        background-color: #facc15;
    }

    .status-error {
        background-color: #ef4444;
    }

    .status-item {
        display: flex;
        align-items: center;
        padding: 0.5rem 0;
        color: #475569;
        font-size: 0.9rem;
    }

    /* Metric cards */
    .metric-card {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: all 0.2s;
    }

    .metric-card:hover {
        box-shadow: 0 4px 6px rgba(0,0,0,0.07);
    }

    .metric-title {
        font-size: 0.75rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 600;
        color: #1e293b;
    }

    .metric-icon {
        color: #64748b;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 6px;
        font-weight: 500;
        letter-spacing: 0.3px;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        border-bottom: 1px solid #e2e8f0;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 500;
        font-size: 1rem;
        color: #64748b;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #1e293b;
    }

    /* Data display */
    .dataframe-container {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Professional spacing */
    .block-container {
        padding-top: 4rem;
        padding-bottom: 2rem;
    }

    /* Icon integration */
    .icon-text {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
    }

    .icon-text i {
        color: #64748b;
    }
</style>
""", unsafe_allow_html=True)

# Paths to model artifacts
MODEL_DIR = Path("results/models")  # Local model directory
EDA_FIGS_DIR = Path("results/eda_figs")
VALIDATION_FIGS_DIR = Path("results/validation/figures")
RESULTS_DIR = Path("results")

# ==================== UTILITY FUNCTIONS ====================

@st.cache_resource
def load_model_artifacts():
    """Load all model artifacts from local directory with error handling"""
    artifacts = {}

    try:
        # Load the local artifacts
        with st.spinner('Loading local model files...'):
            # Load SARIMAX model
            artifacts['model'] = joblib.load(MODEL_DIR / "sarimax_model.pkl")
            artifacts['scaler'] = joblib.load(MODEL_DIR / "scaler.pkl")

            with open(MODEL_DIR / "feature_list.json", "r") as f:
                artifacts['features'] = json.load(f)

            # Load metadata if available, otherwise create basic metadata
            metadata_path = RESULTS_DIR / "final_deployment" / "model_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    artifacts['metadata'] = json.load(f)
            else:
                # Create basic metadata for SARIMAX model
                artifacts['metadata'] = {
                    'model_type': 'SARIMAX',
                    'performance': {
                        'MAE_pct': 0.068,
                        'RMSE_pct': 0.15,
                        'R2': 0.95
                    },
                    'train_size': 0,
                    'test_size': 0,
                    'n_features': 0,
                    'total_size': 4060 
                }

            # Load test predictions and model comparison if available
            test_pred_path = RESULTS_DIR / "test_predictions.csv"
            if test_pred_path.exists():
                artifacts['test_predictions'] = pd.read_csv(test_pred_path)
            
            model_comp_path = RESULTS_DIR / "model_comparison_results.csv"
            if model_comp_path.exists():
                artifacts['model_comparison'] = pd.read_csv(model_comp_path)

        artifacts['status'] = 'success'
        artifacts['message'] = 'All artifacts loaded successfully from local directory'

    except Exception as e:
        artifacts['status'] = 'error'
        artifacts['message'] = f'Error loading artifacts: {str(e)}'

    return artifacts

def check_system_health(artifacts):
    """Check system health and return status"""
    health_checks = {
        'Model Loaded': artifacts.get('model') is not None,
        'Scaler Loaded': artifacts.get('scaler') is not None,
        'Features Loaded': artifacts.get('features') is not None,
        'Metadata Available': artifacts.get('metadata') is not None,
        'Test Data Available': artifacts.get('test_predictions') is not None
    }

    all_healthy = all(health_checks.values())
    return health_checks, all_healthy

def get_feature_defaults(artifacts):
    """Get default values for features based on median of test predictions data"""
    defaults = {
        'mmwr_year': 2025,
        'mmwr_week': 45,
        'aqi_mean': 45.0,
        'aqi_max': 65.0,
        'tavg_mean': 15.0,
        'tmax_mean': 20.0,
        'tmin_mean': 10.0,
        'prcp_sum': 2.5,
        'snow_sum': 0.0,
        'snow_depth_max': 0.0,
        'wind_speed_mean': 4.0,
        'wind_speed_2min_mean': 4.0,
        'wind_speed_5sec_mean': 4.0,
        'aqi_mean_lag_1': 45.0,
        'aqi_mean_lag_2': 45.0,
        'aqi_mean_lag_3': 45.0,
        'aqi_mean_lag_4': 45.0,
        'respiratory_percent_lag_1': 0.35,
        'respiratory_percent_lag_2': 0.35,
        'aqi_mean_roll_mean_4w': 45.0,
        'aqi_mean_roll_mean_8w': 45.0,
        'month': 11,
        'year': 2025,
        'week_of_year': 45,
        'is_missing_aqi': 0,
        'temp_x_winter': 0.0,
        'aqi_x_wind': 180.0,
    }

    categorical_features = [f for f in artifacts['features'] if any(x in f for x in ['season_', 'respiratory_category_', 'aqi_category_'])]
    for feat in categorical_features:
        defaults[feat] = 0

    defaults['season_derived_Fall'] = 1
    defaults['aqi_category_Good'] = 1
    defaults['respiratory_category_ILI'] = 1

    return defaults

def make_prediction(input_data, artifacts):
    """Make prediction using the loaded model"""
    try:
        model = artifacts['model']
        features = artifacts['features']
        input_df = pd.DataFrame([input_data])

        for col in features:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[features]

        model_type = artifacts.get('metadata', {}).get('model_type', '').upper()

        if model_type == 'SARIMAX':
            exog_features = [
                'tavg_mean',
                'respiratory_percent_lag_1',
                'aqi_mean',
                'season_derived_Fall',
                'season_derived_Spring'
            ]

            exog_df = pd.DataFrame()
            for col in exog_features:
                exog_df[col] = input_df[col] if col in input_df.columns else 0
            for col in exog_df.columns:
                if exog_df[col].dtype == 'bool':
                    exog_df[col] = exog_df[col].astype(int)

            forecast_res = model.get_forecast(steps=1, exog=exog_df)
            prediction = float(forecast_res.predicted_mean.iloc[0])
            conf_int = forecast_res.conf_int(alpha=0.05).iloc[0].values
            lower_bound, upper_bound = float(conf_int[0]), float(conf_int[-1])

        else:
            scaler = artifacts['scaler']
            input_scaled = scaler.transform(input_df)
            prediction = float(model.predict(input_scaled)[0])
            mae = artifacts['metadata']['performance'].get('MAE_pct', 0.05)
            lower_bound = max(0, prediction - 1.96 * mae)
            upper_bound = prediction + 1.96 * mae

        return {
            'prediction': prediction,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'interval_width': upper_bound - lower_bound,
            'confidence': 'High' if (upper_bound - lower_bound) < 0.1 else 'Medium' if (upper_bound - lower_bound) < 0.2 else 'Low'
        }

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

# def create_confidence_gauge(interval_width):
#     """Create a gauge chart for model confidence"""
#     if interval_width < 0.1:
#         confidence_score = 90
#         color = "#22c55e"
#     elif interval_width < 0.2:
#         confidence_score = 70
#         color = "#facc15"
#     else:
#         confidence_score = 50
#         color = "#ef4444"

#     fig = go.Figure(go.Indicator(
#         mode = "gauge+number",
#         value = confidence_score,
#         title = {'text': "Model Confidence", 'font': {'size': 20, 'family': 'Inter', 'color': '#334155'}},
#         number = {'suffix': "%", 'font': {'size': 40, 'color': '#1e293b'}},
#         gauge = {
#             'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#cbd5e1'},
#             'bar': {'color': color, 'thickness': 0.75},
#             'bgcolor': "white",
#             'borderwidth': 2,
#             'bordercolor': "#e2e8f0",
#             'steps': [
#                 {'range': [0, 50], 'color': '#f8fafc'},
#                 {'range': [50, 75], 'color': '#f1f5f9'},
#                 {'range': [75, 100], 'color': '#e2e8f0'}
#             ],
#             'threshold': {
#                 'line': {'color': "#64748b", 'width': 3},
#                 'thickness': 0.75,
#                 'value': 85
#             }
#         }
#     ))

#     fig.update_layout(
#         height=300,
#         margin=dict(l=20, r=20, t=50, b=20),
#         paper_bgcolor='white',
#         font={'family': 'Inter', 'color': '#475569'}
#     )
#     return fig

def create_timeseries_plot(artifacts):
    """Create interactive time-series plot with historical and predicted values"""
    df = artifacts['test_predictions'].copy()
    df['week_start'] = pd.to_datetime(df['week_start'])

    # Use sarimax_pred column for predictions
    df_agg = df.groupby('week_start').agg({
        'actual': 'mean',
        'sarimax_pred': 'mean'
    }).reset_index()

    fig = go.Figure()

    # Actual values
    fig.add_trace(go.Scatter(
        x=df_agg['week_start'],
        y=df_agg['actual'],
        mode='lines',
        name='Actual',
        line=dict(color='#334155', width=3),
        hovertemplate='<b>Actual</b><br>Week: %{x|%Y-%m-%d}<br>Value: %{y:.4f}<extra></extra>'
    ))

    # Predicted values
    fig.add_trace(go.Scatter(
        x=df_agg['week_start'],
        y=df_agg['sarimax_pred'],
        mode='lines',
        name='Predicted (SARIMAX)',
        line=dict(color='#64748b', width=2, dash='dash'),
        hovertemplate='<b>Predicted</b><br>Week: %{x|%Y-%m-%d}<br>Value: %{y:.4f}<extra></extra>'
    ))

    today = df_agg['week_start'].max()
    fig.add_vline(
        x=today,
        line_dash="dot",
        line_color="#9e9e9e",
        line_width=2
    )
    fig.add_annotation(
        x=today,
        y=1.02,
        xref="x",
        yref="paper",
        showarrow=False,
        text="Latest Data",
        font=dict(color="#616161", size=11, family="Inter"),
        align="center"
    )

    fig.update_layout(
        title={
            'text': "Historical Performance: Actual vs Predicted",
            'font': {'size': 18, 'family': 'Inter', 'color': '#334155'}
        },
        xaxis_title="Week",
        yaxis_title="Respiratory Visit Proportion",
        hovermode='x unified',
        height=500,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font={'family': 'Inter', 'size': 11, 'color': '#475569'}
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        font={'family': 'Inter', 'color': '#475569'},
        xaxis=dict(
            showgrid=True,
            gridcolor='#f1f5f9',
            showline=True,
            linecolor='#e2e8f0'
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='#f1f5f9',
            showline=True,
            linecolor='#e2e8f0'
        )
    )

    return fig

def generate_report(input_data, prediction_result, artifacts):
    """Generate a downloadable markdown report"""
    report = f"""# Respiratory Admissions Forecast Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Prediction Summary

**Predicted Respiratory Visit Proportion:** {prediction_result['prediction']:.4f} ({prediction_result['prediction']*100:.2f}%)

**95% Prediction Interval:** [{prediction_result['lower_bound']:.4f}, {prediction_result['upper_bound']:.4f}]

**Confidence Level:** {prediction_result['confidence']}

**Interval Width:** {prediction_result['interval_width']:.4f}

---

## Input Parameters

### Time Information
- **MMWR Year:** {input_data.get('mmwr_year', 'N/A')}
- **MMWR Week:** {input_data.get('mmwr_week', 'N/A')}
- **Month:** {input_data.get('month', 'N/A')}
- **Week of Year:** {input_data.get('week_of_year', 'N/A')}

### Air Quality
- **AQI Mean:** {input_data.get('aqi_mean', 'N/A')}
- **AQI Max:** {input_data.get('aqi_max', 'N/A')}

### Temperature
- **Average Temperature:** {input_data.get('tavg_mean', 'N/A')}°C
- **Max Temperature:** {input_data.get('tmax_mean', 'N/A')}°C
- **Min Temperature:** {input_data.get('tmin_mean', 'N/A')}°C

### Precipitation
- **Total Precipitation:** {input_data.get('prcp_sum', 'N/A')} mm
- **Total Snow:** {input_data.get('snow_sum', 'N/A')} mm
- **Max Snow Depth:** {input_data.get('snow_depth_max', 'N/A')} mm

### Wind
- **Mean Wind Speed:** {input_data.get('wind_speed_mean', 'N/A')} m/s

---

## Model Information

**Model Type:** {artifacts['metadata']['model_type']}

**Model Performance:**
- MAE: {artifacts['metadata']['performance']['MAE_pct']:.4f}
- RMSE: {artifacts['metadata']['performance']['RMSE_pct']:.4f}
- R²: {artifacts['metadata']['performance']['R2']:.4f}

**Training Data:**
- Training Samples: {artifacts['metadata'].get('train_size', 'N/A')}
- Test Samples: {artifacts['metadata'].get('test_size', 'N/A')}
- Features: {artifacts['metadata'].get('n_features', 'N/A')}

---

## Disclaimer

⚠️ **IMPORTANT:** This is an academic project and should NOT be used for real-world medical, public health, operational, or policy decisions. Predictions are approximations and may be wrong. Use at your own risk.

---

*Report generated by Respiratory Admissions Forecasting System*
"""
    return report

# ==================== MAIN APP ====================

def main():
    """Main application function"""

    # Load model artifacts
    artifacts = load_model_artifacts()

    # Sidebar
    with st.sidebar:
        st.markdown('<div class="icon-text"><i class="fas fa-server"></i><h3 style="margin:0;">System Status</h3></div>', unsafe_allow_html=True)
        st.markdown("---")

        # System Health Check
        health_checks, all_healthy = check_system_health(artifacts)

        for check, status in health_checks.items():
            status_class = "status-success" if status else "status-error"
            icon = "fa-check-circle" if status else "fa-times-circle"
            status_text = "Online" if status else "Offline"
            st.markdown(f'<div class="status-item"><span class="{status_class} status-indicator"></span><i class="fas {icon}" style="margin-right: 8px; color: {"#22c55e" if status else "#ef4444"};"></i>{check}: {status_text}</div>', unsafe_allow_html=True)

        st.markdown("---")

        if all_healthy:
            st.markdown('<div class="icon-text"><i class="fas fa-microchip"></i><h3 style="margin:0;">Model Information</h3></div>', unsafe_allow_html=True)
            metadata = artifacts['metadata']
            st.markdown(f"""
            <div style="color: #475569; font-size: 0.9rem; line-height: 1.6;">
            <div style="margin: 0.5rem 0;"><i class="fas fa-cube" style="margin-right: 8px; color: #64748b;"></i><strong>Model Type:</strong> {metadata['model_type']}</div>
            <div style="margin: 0.5rem 0;"><i class="fas fa-tag" style="margin-right: 8px; color: #64748b;"></i><strong>Version:</strong> {1.0}</div>
            <div style="margin: 0.5rem 0;"><i class="fas fa-chart-line" style="margin-right: 8px; color: #64748b;"></i><strong>R² Score:</strong> {metadata['performance']['R2']:.4f}</div>
            <div style="margin: 0.5rem 0;"><i class="fas fa-ruler" style="margin-right: 8px; color: #64748b;"></i><strong>MAE:</strong> {metadata['performance']['MAE_pct']:.4f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="icon-text"><i class="fas fa-info-circle"></i><h3 style="margin:0;">About</h3></div>', unsafe_allow_html=True)
        st.markdown("""
        This forecasting system predicts weekly respiratory-related ED visit proportions
        using climate, air quality, and epidemiological data.

        **Academic Project**
        For research purposes only.
        """)

    # Main header
    st.markdown('<p class="main-header">Respiratory Admissions Forecasting System</p>', unsafe_allow_html=True)
    st.markdown('<p class="main-subheader">Predictive analytics for respiratory-related emergency department visits using environmental and epidemiological factors</p>', unsafe_allow_html=True)

    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Overview", "Forecasting", "Research & Analysis"])

    # ==================== TAB 1: OVERVIEW & DISCLAIMER ====================
    with tab1:
        st.markdown('<div class="section-header">Project Overview</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("""
            ### About This Project

            This application provides predictive analytics for respiratory-related emergency department visits
            in Chicago based on environmental and epidemiological factors.

            **Objective:** Forecast weekly respiratory visit proportions using:
            - Climate data (temperature, precipitation, wind)
            - Air Quality Index (AQI) measurements  
            - Epidemiological signals (historical trends)

            **Methodology:** Multiple forecasting models were evaluated:
            - **SARIMAX** (Seasonal AutoRegressive Integrated Moving Average)
            - **LightGBM** (Gradient Boosting)
            - **Ridge Regression**
            - **Random Forest**

            The **SARIMAX** model was selected for production deployment based on:
            - Good performance (R² = 0.95, MAE = 0.068)
            - Native prediction intervals
            - Excellent seasonality modeling
            - High interpretability
            - Robustness even with less number of records
            """)

        with col2:
            if all_healthy:
                metadata = artifacts['metadata']

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon"><i class="fas fa-database"></i></div>
                    <div class="metric-title">Total Observations</div>
                    <div class="metric-value">{metadata.get('total_size', 0) }</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon"><i class="fas fa-chart-area"></i></div>
                    <div class="metric-title">R² Score</div>
                    <div class="metric-value">{metadata['performance']['R2']:.4f}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon"><i class="fas fa-ruler"></i></div>
                    <div class="metric-title">Mean Absolute Error</div>
                    <div class="metric-value">{metadata['performance']['MAE_pct']:.4f}</div>
                </div>
                """, unsafe_allow_html=True)

        # Correlation Evidence
        st.markdown('<div class="section-header">Key Finding: Climate-AQI-Respiratory Correlation</div>', unsafe_allow_html=True)
        
        st.markdown("""
        The interaction heatmap below demonstrates the correlation between climate factors (temperature), 
        air quality (AQI), and respiratory emergency department visit proportions. This evidence supports 
        the model's use of these environmental variables for predicting respiratory health outcomes.
        """)
        
        if (EDA_FIGS_DIR / "interaction_heatmap_aqi_temp.png").exists():
            st.image(str(EDA_FIGS_DIR / "interaction_heatmap_aqi_temp.png"), 
                    caption="Interaction Heatmap: Temperature × AQI Impact on Respiratory Percentage",
                    use_column_width=True)
        else:
            st.info("Interaction heatmap visualization not available.")
            
            
            
        # Disclaimer
        st.markdown('<div class="section-header">Important Disclaimer</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="alert-box alert-warning">
            <h4 style="margin-top:0;">Academic Research Project</h4>
            <ul style="margin-bottom:0;">
                <li>This is an <strong>educational and research project</strong> developed for academic purposes</li>
                <li><strong>Not intended</strong> for real-world medical, public health, operational, or policy decisions</li>
                <li>Predictions are <strong>statistical approximations</strong> and may contain errors</li>
                <li><strong>Use at your own risk</strong> - do not rely on these predictions for critical decisions</li>
                <li>For demonstration and research purposes only</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # Data Sources
        st.markdown('<div class="section-header">Data Sources</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="icon-text"><i class="fas fa-hospital"></i><strong>Respiratory ED Visits</strong></div>
            - Source: Chicago Open Data Portal
            - Weekly respiratory-related emergency department visits
            - Categories: ILI, COVID-19, RSV, Influenza
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="icon-text"><i class="fas fa-cloud-sun"></i><strong>Climate Data</strong></div>
            - Source: NOAA
            - Temperature, precipitation, snow, wind speed
            - Daily observations aggregated weekly
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="icon-text"><i class="fas fa-wind"></i><strong>Air Quality</strong></div>
            - Source: EPA Air Quality System
            - AQI (Air Quality Index) measurements
            - Daily mean and maximum values
            """, unsafe_allow_html=True)


    # ==================== TAB 2: FORECASTING & WHAT-IF ====================
    with tab2:
        if not all_healthy:
            st.markdown("""
            <div class="alert-box alert-error">
                <strong>System Error:</strong> Cannot load forecasting tool. Please check system status in the sidebar.
            </div>
            """, unsafe_allow_html=True)
            return

        st.markdown('<div class="section-header">Forecasting & Scenario Analysis</div>', unsafe_allow_html=True)

        # Initialize session state
        if 'input_data' not in st.session_state:
            st.session_state.input_data = get_feature_defaults(artifacts)
        if 'prediction_result' not in st.session_state:
            st.session_state.prediction_result = None

        # Input form
        st.markdown('<h4 class="icon-text"><i class="fas fa-sliders-h"></i>Input Parameters</h4>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown('<div class="icon-text"><i class="fas fa-clock"></i><strong>Time</strong></div>', unsafe_allow_html=True)
            st.session_state.input_data['mmwr_year'] = st.number_input(
                "MMWR Year",
                min_value=2020,
                max_value=2030,
                value=st.session_state.input_data['mmwr_year']
            )

            st.session_state.input_data['mmwr_week'] = st.number_input(
                "MMWR Week",
                min_value=1,
                max_value=53,
                value=st.session_state.input_data['mmwr_week']
            )

            st.session_state.input_data['month'] = st.number_input(
                "Month",
                min_value=1,
                max_value=12,
                value=st.session_state.input_data['month']
            )

        with col2:
            st.markdown('<div class="icon-text"><i class="fas fa-wind"></i><strong>Air Quality</strong></div>', unsafe_allow_html=True)
            st.session_state.input_data['aqi_mean'] = st.number_input(
                "AQI Mean",
                min_value=0.0,
                max_value=500.0,
                value=st.session_state.input_data['aqi_mean'],
                step=1.0
            )

            st.session_state.input_data['aqi_max'] = st.number_input(
                "AQI Max",
                min_value=0.0,
                max_value=500.0,
                value=st.session_state.input_data['aqi_max'],
                step=1.0
            )

        with col3:
            st.markdown('<div class="icon-text"><i class="fas fa-temperature-half"></i><strong>Temperature (°C)</strong></div>', unsafe_allow_html=True)
            st.session_state.input_data['tavg_mean'] = st.number_input(
                "Average",
                min_value=-30.0,
                max_value=50.0,
                value=st.session_state.input_data['tavg_mean'],
                step=0.5
            )

            st.session_state.input_data['tmax_mean'] = st.number_input(
                "Maximum",
                min_value=-30.0,
                max_value=50.0,
                value=st.session_state.input_data['tmax_mean'],
                step=0.5
            )

            st.session_state.input_data['tmin_mean'] = st.number_input(
                "Minimum",
                min_value=-30.0,
                max_value=50.0,
                value=st.session_state.input_data['tmin_mean'],
                step=0.5
            )

        with col4:
            st.markdown('<div class="icon-text"><i class="fas fa-cloud-rain"></i><strong>Weather</strong></div>', unsafe_allow_html=True)
            st.session_state.input_data['prcp_sum'] = st.number_input(
                "Precipitation (mm)",
                min_value=0.0,
                max_value=200.0,
                value=st.session_state.input_data['prcp_sum'],
                step=0.5
            )

            st.session_state.input_data['wind_speed_mean'] = st.number_input(
                "Wind Speed (m/s)",
                min_value=0.0,
                max_value=30.0,
                value=st.session_state.input_data['wind_speed_mean'],
                step=0.5
            )

        # Advanced features
        with st.expander("Advanced Features (Lags & Rolling Averages)"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**AQI Lags**")
                for i in range(1, 5):
                    st.session_state.input_data[f'aqi_mean_lag_{i}'] = st.number_input(
                        f"Week -{i}",
                        min_value=0.0,
                        max_value=500.0,
                        value=st.session_state.input_data[f'aqi_mean_lag_{i}'],
                        step=1.0,
                        key=f'aqi_lag_{i}'
                    )

            with col2:
                st.markdown("**Respiratory Lags**")
                for i in range(1, 3):
                    st.session_state.input_data[f'respiratory_percent_lag_{i}'] = st.number_input(
                        f"Week -{i}",
                        min_value=0.0,
                        max_value=5.0,
                        value=st.session_state.input_data[f'respiratory_percent_lag_{i}'],
                        step=0.01,
                        key=f'resp_lag_{i}'
                    )

            with col3:
                st.markdown("**Rolling Averages**")
                st.session_state.input_data['aqi_mean_roll_mean_4w'] = st.number_input(
                    "4-week AQI avg",
                    min_value=0.0,
                    max_value=500.0,
                    value=st.session_state.input_data['aqi_mean_roll_mean_4w'],
                    step=1.0
                )
                st.session_state.input_data['aqi_mean_roll_mean_8w'] = st.number_input(
                    "8-week AQI avg",
                    min_value=0.0,
                    max_value=500.0,
                    value=st.session_state.input_data['aqi_mean_roll_mean_8w'],
                    step=1.0
                )

        # Action buttons
        col1, col2, col3 = st.columns([1, 1, 2])

        with col1:
            if st.button("Generate Prediction", type="primary", use_container_width=True):
                with st.spinner("Generating prediction..."):
                    st.session_state.input_data['year'] = st.session_state.input_data['mmwr_year']
                    st.session_state.input_data['week_of_year'] = st.session_state.input_data['mmwr_week']
                    st.session_state.input_data['wind_speed_2min_mean'] = st.session_state.input_data['wind_speed_mean']
                    st.session_state.input_data['wind_speed_5sec_mean'] = st.session_state.input_data['wind_speed_mean']
                    st.session_state.input_data['aqi_x_wind'] = st.session_state.input_data['aqi_mean'] * st.session_state.input_data['wind_speed_mean']

                    st.session_state.prediction_result = make_prediction(st.session_state.input_data, artifacts)

                    if st.session_state.prediction_result:
                        st.markdown("""
                        <div class="alert-box alert-success">
                            <strong>Success:</strong> Prediction generated successfully
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="alert-box alert-error">
                            <strong>Error:</strong> Prediction failed. Please check your inputs.
                        </div>
                        """, unsafe_allow_html=True)

        with col2:
            if st.button("Reset to Defaults", use_container_width=True):
                st.session_state.input_data = get_feature_defaults(artifacts)
                st.session_state.prediction_result = None
                st.rerun()

        # Display results
        if st.session_state.prediction_result:
            st.markdown("---")
            st.markdown('<h4 class="icon-text"><i class="fas fa-chart-bar"></i>Prediction Results</h4>', unsafe_allow_html=True)

            result = st.session_state.prediction_result

            # KPI display
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-icon"><i class="fas fa-chart-line"></i></div>
                    <div class="kpi-value">{result['prediction']*100:.2f}%</div>
                    <div class="kpi-label">Predicted Proportion</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-icon"><i class="fas fa-arrow-down"></i></div>
                    <div class="kpi-value">{result['lower_bound']*100:.2f}%</div>
                    <div class="kpi-label">Lower Bound (95%)</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-icon"><i class="fas fa-arrow-up"></i></div>
                    <div class="kpi-value">{result['upper_bound']*100:.2f}%</div>
                    <div class="kpi-label">Upper Bound (95%)</div>
                </div>
                """, unsafe_allow_html=True)

            with col4:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-icon"><i class="fas fa-gauge-high"></i></div>
                    <div class="kpi-value">{result['confidence']}</div>
                    <div class="kpi-label">Confidence Level</div>
                </div>
                """, unsafe_allow_html=True)

            col1, col2 = st.columns([1, 1])
            
            with col1:
                # Confidence gauge
                # fig_gauge = create_confidence_gauge(result['interval_width'])
                # st.plotly_chart(fig_gauge, use_container_width=True)

            # with col2:
                st.markdown("#### Interpretation")
                st.markdown(f"""
                The model predicts a respiratory visit proportion of **{result['prediction']*100:.2f}%** for the specified week.
                
                **Confidence Interval:**  
                With 95% confidence, the true value lies between **{result['lower_bound']*100:.2f}%** and **{result['upper_bound']*100:.2f}%**.
                
                **Interval Width:** {result['interval_width']*100:.2f}%  
                (Narrower intervals indicate higher confidence)
                """)

        # Scenario analysis
        st.markdown("---")
        st.markdown('<h4 class="icon-text"><i class="fas fa-flask"></i>Scenario Analysis</h4>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Air Quality Impact**")
            aqi_adjustment = st.slider(
                "Adjust AQI by:",
                min_value=-50,
                max_value=50,
                value=0
            )

            if aqi_adjustment != 0 and st.session_state.prediction_result:
                adjusted_input = st.session_state.input_data.copy()
                adjusted_input['aqi_mean'] += aqi_adjustment
                adjusted_input['aqi_max'] += aqi_adjustment
                adjusted_input['aqi_x_wind'] = adjusted_input['aqi_mean'] * adjusted_input['wind_speed_mean']

                adjusted_result = make_prediction(adjusted_input, artifacts)
                if adjusted_result:
                    change = (adjusted_result['prediction'] - st.session_state.prediction_result['prediction']) * 100
                    st.metric(
                        "Impact on Prediction",
                        f"{adjusted_result['prediction']*100:.2f}%",
                        f"{change:+.2f}%"
                    )

        with col2:
            st.markdown("**Temperature Impact**")
            temp_adjustment = st.slider(
                "Adjust Temperature by (°C):",
                min_value=-10,
                max_value=10,
                value=0
            )

            if temp_adjustment != 0 and st.session_state.prediction_result:
                adjusted_input = st.session_state.input_data.copy()
                adjusted_input['tavg_mean'] += temp_adjustment
                adjusted_input['tmax_mean'] += temp_adjustment
                adjusted_input['tmin_mean'] += temp_adjustment

                adjusted_result = make_prediction(adjusted_input, artifacts)
                if adjusted_result:
                    change = (adjusted_result['prediction'] - st.session_state.prediction_result['prediction']) * 100
                    st.metric(
                        "Impact on Prediction",
                        f"{adjusted_result['prediction']*100:.2f}%",
                        f"{change:+.2f}%"
                    )

        # Time series
        st.markdown("---")
        st.markdown('<h4 class="icon-text"><i class="fas fa-history"></i>Historical Performance</h4>', unsafe_allow_html=True)
        fig_ts = create_timeseries_plot(artifacts)
        st.plotly_chart(fig_ts, use_container_width=True)

        # Download section
        st.markdown("---")
        st.markdown('<h4 class="icon-text"><i class="fas fa-download"></i>Export Options</h4>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.session_state.prediction_result:
                pred_df = pd.DataFrame([{
                    'prediction': st.session_state.prediction_result['prediction'],
                    'lower_bound': st.session_state.prediction_result['lower_bound'],
                    'upper_bound': st.session_state.prediction_result['upper_bound'],
                    'confidence': st.session_state.prediction_result['confidence'],
                    **st.session_state.input_data
                }])

                csv = pred_df.to_csv(index=False)
                st.download_button(
                    label="Download Prediction (CSV)",
                    data=csv,
                    file_name=f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        with col2:
            csv_test = artifacts['test_predictions'].to_csv(index=False)
            st.download_button(
                label="Download Test Set (CSV)",
                data=csv_test,
                file_name="test_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col3:
            if st.session_state.prediction_result:
                report = generate_report(st.session_state.input_data, st.session_state.prediction_result, artifacts)
                st.download_button(
                    label="Download Report (MD)",
                    data=report,
                    file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown",
                    use_container_width=True
                )

    # ==================== TAB 3: RESEARCH & EDA ====================
    with tab3:
        st.markdown('<div class="section-header">Research & Analysis</div>', unsafe_allow_html=True)

        st.markdown("### Exploratory Data Analysis")

        # Time series
        st.markdown("#### Time Series Analysis")
        col1, col2 = st.columns(2)

        with col1:
            if (EDA_FIGS_DIR / "ts_respiratory_percent.png").exists():
                st.image(str(EDA_FIGS_DIR / "ts_respiratory_percent.png"), caption="Respiratory Visit % Over Time")

        with col2:
            if (EDA_FIGS_DIR / "seasonality_decomposition.png").exists():
                st.image(str(EDA_FIGS_DIR / "seasonality_decomposition.png"), caption="Seasonal Decomposition")

        col1, col2 = st.columns(2)

        with col1:
            if (EDA_FIGS_DIR / "ts_aqi_mean.png").exists():
                st.image(str(EDA_FIGS_DIR / "ts_aqi_mean.png"), caption="AQI Over Time")

        with col2:
            if (EDA_FIGS_DIR / "ts_tavg_mean.png").exists():
                st.image(str(EDA_FIGS_DIR / "ts_tavg_mean.png"), caption="Temperature Over Time")

        # Distributions
        st.markdown("---")
        st.markdown("#### Distributions & Relationships")

        col1, col2 = st.columns(2)

        with col1:
            if (EDA_FIGS_DIR / "dist_histograms.png").exists():
                st.image(str(EDA_FIGS_DIR / "dist_histograms.png"), caption="Distribution Histograms")

        with col2:
            if (EDA_FIGS_DIR / "dist_boxplots_by_season.png").exists():
                st.image(str(EDA_FIGS_DIR / "dist_boxplots_by_season.png"), caption="Seasonal Boxplots")

        # Model comparison
        st.markdown("---")
        st.markdown("### Model Comparison & Selection")

        if all_healthy:
            st.dataframe(
                artifacts['model_comparison'],
                use_container_width=True,
                hide_index=True
            )

            if (RESULTS_DIR / "model_comparison.png").exists():
                st.image(str(RESULTS_DIR / "model_comparison.png"), caption="Model Performance Metrics")
        
        # Model Selection Rationale
        st.markdown("#### Selected Model: SARIMAX (Enhanced with Exogenous Variables)")
        
        st.markdown("""
        After evaluating multiple machine learning and statistical models, **SARIMAX** was selected as the final model for this Proof of Concept.  
        This decision prioritizes **theoretical soundness, interpretability, temporal awareness, and uncertainty estimation**, which are critical for an academic, health-related forecasting system.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Why SARIMAX?**
            
            **Explicit Time-Series Modeling**
            - Directly models trend, seasonality, and autocorrelation
            - Respiratory admissions exhibit strong seasonal cycles
            - Structurally well-suited for temporal patterns
            
            **Meaningful Environmental Integration**
            - Exogenous variables (AQI, temperature, precipitation) as external regressors
            - Clear attribution of environmental influence
            - Separation of temporal effects from external drivers
            
            **Native Uncertainty Quantification**
            - Prediction intervals by design
            - Statistically grounded confidence estimates
            - Essential for risk communication and decision support
            """)
        
        with col2:
            st.markdown("""
            **Additional Advantages**
            
            **Interpretability & Transparency**
            - AR terms → persistence effects
            - MA terms → shock correction  
            - Seasonal terms → cyclical behavior
            - Exogenous coefficients → environmental impact
            
            **Robustness on Limited Data**
            - Stable with ~4,000 observations
            - Does not require massive datasets
            - Avoids overfitting complex patterns
            
            **Performance**
            - MAE: 0.0686 | RMSE: 0.1591 | R²: 0.9483
            - Competitive accuracy with superior interpretability
            """)
        
        with st.expander("Why Not Other Models?"):
            st.markdown("""
            | Model | Reason Not Selected |
            |-------|---------------------|
            | **Random Forest** | Weak temporal structure, no native uncertainty quantification |
            | **LightGBM / DART** | Higher complexity, limited interpretability for health contexts |
            | **Linear Models** | Underfit seasonal and temporal dynamics |
            
            **Role of Other Models:**
            - LightGBM/Random Forest serve as performance benchmarks
            - Linear models provide baseline comparisons
            - Tree models support explainability via SHAP analysis (secondary)
            """)

        # SHAP
        st.markdown("---")
        st.markdown("### Feature Importance (SHAP Analysis)")

        col1, col2 = st.columns(2)

        with col1:
            if (RESULTS_DIR / "shap_summary_plot.png").exists():
                st.image(str(RESULTS_DIR / "shap_summary_plot.png"), caption="SHAP Summary")

        with col2:
            if (RESULTS_DIR / "shap_bar_plot.png").exists():
                st.image(str(RESULTS_DIR / "shap_bar_plot.png"), caption="SHAP Feature Importance")

        # Methodology
        st.markdown("---")
        st.markdown("### Methodology")

        with st.expander("View Complete Pipeline"):
            st.markdown("""
            **1. Data Sourcing**
            - Respiratory data from Chicago Open Data Portal
            - Climate data from NOAA
            - Air quality from EPA AQS

            **2. Preprocessing**
            - Missing value imputation
            - Weekly aggregation
            - Outlier removal

            **3. Feature Engineering**
            - Temporal features (year, week, month, season)
            - Lag features (1-4 weeks)
            - Rolling averages (4-week, 8-week)
            - Interaction terms

            **4. Model Training**
            - Multiple model evaluation
            - Time series cross-validation
            - Hyperparameter tuning

            **5. Validation**
            - Model validation using validation sets
            - Residual analysis

            """)

        # References
        with st.expander("References & Citations"):
            st.markdown("""
            **Data Sources:**
            1. Chicago Department of Public Health (2024). IDPH EMTSS Hospital ED Visits
            2. NOAA National Centers for Environmental Information (2024). Climate Data Online
            3. U.S. EPA Air Quality System (2024)

            **Methodology:**
            - Box, G.E., et al. (2015). Time series analysis: forecasting and control
            - Hyndman, R.J. & Athanasopoulos, G. (2021). Forecasting: principles and practice
            - Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree

            **Software:**
            - statsmodels, scikit-learn, LightGBM, Streamlit, Plotly
            """)

if __name__ == "__main__":
    main()