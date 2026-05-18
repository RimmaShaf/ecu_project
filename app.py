"""
Wooroloo Bushfire Severity Predictor — Production Streamlit Application.

Architecture:
  - Section 1: Narrative + interactive scatter-mapbox of the dataset
  - Section 2: Sidebar simulation controls with input validation
  - Section 3: Schema-ordered prediction + dynamic risk label

Training is intentionally absent from this file; the model is loaded
from pre-trained weights in models/bushfire_model.joblib.
"""

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

from src.data_pipeline import load_and_audit_data

# ---------------------------------------------------------------------------
# Page config — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Wooroloo Bushfire Severity Predictor",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached loaders — avoids re-reading disk on every widget interaction
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model() -> RandomForestRegressor:
    """Load pre-trained Random Forest from disk once and pin it in memory."""
    return joblib.load("models/bushfire_model.joblib")


@st.cache_data
def load_schema() -> list[str]:
    """Load the ordered feature list so predictions always match training order."""
    with open("models/feature_schema.json") as f:
        return json.load(f)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load and audit the raw CSV; cache the clean DataFrame for map rendering."""
    df, _ = load_and_audit_data("data/WF_Data_V3.csv")
    return df


# ---------------------------------------------------------------------------
# Section 1 — Narrative & Historical Scatter-Mapbox
# ---------------------------------------------------------------------------

st.title("🌲 Wooroloo Bushfire Severity Predictor")

st.markdown(
    """
    The **2021 Wooroloo Bushfire** ignited on 1 February 2021 in the Wooroloo district,
    approximately 70 km east of Perth, Western Australia.  Driven by extreme heat
    (temperatures exceeding 44 °C), low relative humidity, and strong easterly winds,
    the fire burned through roughly **86,000 hectares** within 72 hours — making it
    the most destructive blaze in the Perth Hills region in 50 years.  It destroyed
    over 80 homes and left large areas of native bushland and private farmland
    severely scorched.  The dataset below records the **Relativised Burn Ratio (RBR)**
    burn-severity index measured at sensor points across the fire ground, alongside
    terrain, vegetation, and meteorological covariates captured at acquisition time.
    """
)

# Load data for map rendering
df: pd.DataFrame = load_data()

# Rename spatial columns to the conventional lat/lon names plotly expects
df_map: pd.DataFrame = df.rename(columns={"POINT_X": "lon", "POINT_Y": "lat"})

# scatter_mapbox gives an interactive point-cloud coloured by burn severity
fig_map = px.scatter_mapbox(
    df_map,
    lat="lat",
    lon="lon",
    color="RF_RBR",
    color_continuous_scale="YlOrRd",
    size_max=8,
    zoom=10,
    mapbox_style="open-street-map",
    labels={"RF_RBR": "Burn Severity (RBR)"},
    title="Sensor Points — Burn Severity Across the Wooroloo Fire Ground",
    hover_data={"lat": ":.4f", "lon": ":.4f", "RF_RBR": ":.3f"},
)
fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0}, height=500)

st.plotly_chart(fig_map, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 2 — Sidebar Simulation Controls
# ---------------------------------------------------------------------------

st.sidebar.header("Simulation Controls")
st.sidebar.markdown("Adjust environmental conditions to simulate a prediction scenario.")

# Each widget captures one feature value used by the trained model.
# Ranges are set to realistic physical bounds for the study region.

elevation: int = st.sidebar.slider(
    "Elevation (m)",
    min_value=0,
    max_value=1200,
    value=300,
    step=10,
    help="Terrain elevation above sea level.",
)

sdi: float = st.sidebar.number_input(
    "SDI (Soil Dryness Index)",
    min_value=0.0,
    value=50.0,
    step=0.1,
    help="Higher values indicate drier soil conditions.",
)

aspect: int = st.sidebar.slider(
    "Aspect (°)",
    min_value=0,
    max_value=360,
    value=180,
    step=1,
    help="Compass bearing of the slope face (0 = North).",
)

slope: int = st.sidebar.slider(
    "Slope (°)",
    min_value=0,
    max_value=90,
    value=10,
    step=1,
    help="Steepness of terrain in degrees.",
)

temperature: float = st.sidebar.slider(
    "Temperature (°C)",
    min_value=-5,
    max_value=50,
    value=30,
    step=1,
    help="Ambient air temperature at acquisition time.",
)

wind_speed: float = st.sidebar.number_input(
    "Wind Speed (km/h)",
    min_value=0.0,
    max_value=200.0,
    value=20.0,
    step=1.0,
    help="Surface wind speed in km/h.",
)

# --- Input validation ---
# Guard against physically impossible or out-of-range values before inference.
if sdi < 0:
    st.sidebar.error("SDI cannot be negative.")
    st.stop()

if wind_speed > 200:
    st.sidebar.error("Wind speed exceeds plausible range.")
    st.stop()

st.divider()

# ---------------------------------------------------------------------------
# Section 3 — Prediction & Dynamic Risk Label
# ---------------------------------------------------------------------------

st.subheader("Prediction")

# Load schema to ensure features are passed in the exact order used at training time.
# Mismatched column order is a common silent source of prediction errors.
schema: list[str] = load_schema()

# Map human-readable sidebar labels to the dataset column names used in training.
# This lookup bridges the UI layer and the ML layer without hardcoding column order.
user_inputs: dict[str, Any] = {
    "TPI": 0.0,       # not exposed in UI — use column mean approximation (neutral 0)
    "TWI": 0.0,       # not exposed in UI — neutral placeholder
    "Slope": float(slope),
    "Asp_C": float(aspect),
    "Elev": float(elevation),
    "YSLB": 0.0,      # Years Since Last Burn — not exposed in UI
    "WS": wind_speed,
    "WSA": wind_speed,   # Wind Speed Anomaly — approximate as same value
    "WDC": 0.0,       # Wind Direction Cosine — not exposed in UI
    "WDAC": 0.0,      # Wind Direction Anomaly Cosine — not exposed in UI
    "KBDI": 0.0,      # Keetch-Byram Drought Index — not exposed in UI
    "AT": temperature,
    "DPT": 0.0,       # Dew Point Temperature — not exposed in UI
    "RH": 0.0,        # Relative Humidity — not exposed in UI
    "WBT": 0.0,       # Wet Bulb Temperature — not exposed in UI
    "SDI": sdi,
}

# Build the feature vector in schema order — order must precisely match training.
feature_vector: np.ndarray = np.array([[user_inputs[feat] for feat in schema]])

model: RandomForestRegressor = load_model()
prediction: float = float(model.predict(feature_vector)[0])

# Display the numeric prediction prominently
st.metric("Predicted Burn Severity (RBR)", f"{prediction:.2f}")

# Dynamic risk classification based on RBR thresholds
if prediction < 0.3:
    risk_level = "Low Risk"
    risk_color = "green"
    risk_detail = "Conditions suggest minimal fire spread or burn intensity."
elif prediction <= 0.6:
    risk_level = "Moderate Risk"
    risk_color = "orange"
    risk_detail = "Conditions favour moderate burn severity — elevated caution advised."
else:
    risk_level = "High Risk"
    risk_color = "red"
    risk_detail = "Conditions indicate high burn severity — extreme caution required."

st.markdown(
    f"**Risk Classification:** :{risk_color}[{risk_level}]  \n{risk_detail}"
)

st.caption(
    "Model: RandomForestRegressor trained on ECU Dataset 140 (Wooroloo Bushfire Severity). "
    "Features not exposed in the sidebar are held at neutral/zero values."
)
