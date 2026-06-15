"""
Wooroloo Bushfire Severity Predictor — Streamlit UI

Loads a pre-trained RandomForestRegressor from models/bushfire_model.joblib
and predicts the Relativised Burn Ratio (RBR_F1) from 16 terrain and
weather features collected at each measurement point.

NOTE: Model training never happens here. All inference uses the
pre-built .joblib artefact produced by src/ml_engine.py.
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

from src.data_pipeline import load_and_audit_data


# ---------------------------------------------------------------------------
# Cached resource / data loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model() -> RandomForestRegressor:
    """Load the pre-trained RandomForest from disk exactly once per session."""
    return joblib.load("models/bushfire_model.joblib")


@st.cache_data
def load_schema() -> list[str]:
    """Return the ordered list of feature names that the model was trained on."""
    with open("models/feature_schema.json") as f:
        return json.load(f)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load and lightly audit the Wooroloo CSV; return the clean DataFrame."""
    df, _ = load_and_audit_data("data/WF_Data_V3.csv")
    return df


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Wooroloo Bushfire Severity Predictor",
    page_icon="🌲",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Section 1 — Narrative & map
# ---------------------------------------------------------------------------

st.title("🌲 Wooroloo Bushfire Severity Predictor")

st.markdown(
    """
    The **2021 Wooroloo Bushfire** (Western Australia) burned more than 86,000 hectares
    of bushland and properties north-east of Perth between 1–4 February 2021, driven by
    record-breaking heat and erratic Easterly winds. This tool uses a Random Forest model
    trained on terrain and weather variables captured at each measurement point across the
    fire scar to predict the **Relativised Burn Ratio (RBR)** — a satellite-derived index
    of fire severity. Adjust the sliders in the sidebar to simulate different ignition
    conditions and see the predicted severity change in real time.
    """
)

# Load data for the map (cached after first load)
df: pd.DataFrame = load_data()

# Scatter-mapbox showing observed burn severity categories across the fire scar
fig_map = px.scatter_mapbox(
    df,
    lat="POINT_Y",
    lon="POINT_X",
    color="RF_RBRcat",
    color_discrete_map={
        "Unburnt": "green",
        "Low": "yellow",
        "Moderate": "orange",
        "High": "red",
    },
    mapbox_style="open-street-map",
    zoom=10,
    height=450,
    title="Observed Burn Severity — Wooroloo Fire Scar",
    labels={"RF_RBRcat": "Burn Category"},
)
fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
st.plotly_chart(fig_map, use_container_width=True)


# ---------------------------------------------------------------------------
# Section 2 — Sidebar: 16 feature inputs in two expanders
# ---------------------------------------------------------------------------

st.sidebar.header("Simulation Controls")
st.sidebar.caption(
    "Adjust terrain and weather conditions to simulate a hypothetical ignition scenario."
)

# -- Expander 1: Terrain & Fuel -----------------------------------------------
with st.sidebar.expander("🏔️ Terrain & Fuel", expanded=True):
    elev: int = st.slider(
        "Elev — Elevation (m)", min_value=10, max_value=325, value=180,
        help="Elevation of the measurement point above sea level."
    )
    slope: float = st.slider(
        "Slope — Slope (°)", min_value=0.0, max_value=25.0, value=8.0, step=0.5,
        help="Terrain slope in degrees; steeper slopes accelerate fire spread."
    )
    asp_c: float = st.slider(
        "Asp_C — Aspect cosine", min_value=-1.0, max_value=1.0, value=0.0, step=0.05,
        help="Cosine of aspect angle (−1 = south-facing, +1 = north-facing)."
    )
    tpi: int = st.slider(
        "TPI — Topographic Position Index", min_value=-60, max_value=46, value=0,
        help="Relative position of a point to its surrounding landscape."
    )
    twi: float = st.slider(
        "TWI — Topographic Wetness Index", min_value=-8.0, max_value=11.0, value=2.0, step=0.5,
        help="Index of soil moisture accumulation based on upslope area and slope."
    )
    yslb: int = st.slider(
        "YSLB — Years since last burn", min_value=2, max_value=65, value=20,
        help="Fuel accumulation proxy; longer intervals generally increase fire intensity."
    )

# -- Expander 2: Weather at Ignition ------------------------------------------
with st.sidebar.expander("🌡️ Weather at Ignition", expanded=True):
    at: float = st.slider(
        "AT — Air Temp (°C)", min_value=24.0, max_value=36.0, value=30.0, step=0.5,
        help="Ambient air temperature at time of ignition."
    )
    rh: int = st.slider(
        "RH — Relative Humidity (%)", min_value=11, max_value=40, value=20,
        help="Relative humidity as a percentage; lower values dry out fuel faster."
    )
    dpt: float = st.slider(
        "DPT — Dew Point (°C)", min_value=0.0, max_value=18.0, value=8.0, step=0.5,
        help="Dew point temperature; a proxy for atmospheric moisture content."
    )
    wbt: float = st.slider(
        "WBT — Wet Bulb Temp (°C)", min_value=14.0, max_value=24.0, value=18.0, step=0.5,
        help="Wet bulb temperature; combines heat and humidity effects."
    )
    ws: int = st.slider(
        "WS — Wind Speed (km/h)", min_value=8, max_value=31, value=18,
        help="Instantaneous wind speed at time of ignition."
    )
    wsa: int = st.slider(
        "WSA — Wind Speed Avg (km/h)", min_value=9, max_value=29, value=18,
        help="Time-averaged wind speed leading up to ignition."
    )
    wdc: float = st.slider(
        "WDC — Wind Dir cosine", min_value=-1.0, max_value=1.0, value=0.0, step=0.05,
        help="Cosine of instantaneous wind direction."
    )
    wdac: float = st.slider(
        "WDAC — Wind Dir Avg cosine", min_value=-1.0, max_value=1.0, value=0.0, step=0.05,
        help="Cosine of time-averaged wind direction."
    )
    kbdi: int = st.slider(
        "KBDI — Keetch-Byram Drought Index", min_value=157, max_value=165, value=161,
        help="Soil and deep duff moisture deficit; higher values indicate drier conditions."
    )
    sdi: int = st.slider(
        "SDI — Severity/Drought Index", min_value=184, max_value=193, value=188,
        help="Composite drought severity index used in fire danger rating."
    )

# -- Input validation ---------------------------------------------------------
if rh < 0 or rh > 100:
    st.sidebar.error("RH must be 0–100%.")
    st.stop()
if elev < 0:
    st.sidebar.error("Elevation cannot be negative.")
    st.stop()


# ---------------------------------------------------------------------------
# Section 3 — Prediction
# ---------------------------------------------------------------------------

st.subheader("🔥 Burn Severity Prediction")
st.caption(
    "The model predicts the Relativised Burn Ratio (RBR) from your chosen "
    "terrain and weather inputs. RBR > 0.48 is associated with severe fire."
)

# Build feature dict and assemble vector in schema order to match training
schema: list[str] = load_schema()

user_inputs: dict[str, float] = {
    "TPI": float(tpi),
    "TWI": float(twi),
    "Slope": float(slope),
    "Asp_C": float(asp_c),
    "Elev": float(elev),
    "YSLB": float(yslb),
    "WS": float(ws),
    "WSA": float(wsa),
    "WDC": float(wdc),
    "WDAC": float(wdac),
    "KBDI": float(kbdi),
    "AT": float(at),
    "DPT": float(dpt),
    "RH": float(rh),
    "WBT": float(wbt),
    "SDI": float(sdi),
}

# Assemble in the exact order recorded in feature_schema.json
feature_vector: np.ndarray = np.array([[user_inputs[feat] for feat in schema]])

model: RandomForestRegressor = load_model()
prediction: float = float(model.predict(feature_vector)[0])

# Display the raw predicted RBR value
st.metric(
    label="Predicted RBR (burn severity)",
    value=f"{prediction:.3f}",
    help="Relativised Burn Ratio: 0 = unburnt, ~1 = maximum severity.",
)

# Risk label — thresholds derived from dataset Q1 (0.24) and Q3 (0.48)
if prediction < 0.24:
    st.success(
        "🟢 **Low / Unburnt** — Conditions unlikely to support severe fire spread."
    )
elif prediction < 0.48:
    st.warning(
        "🟡 **Moderate** — Monitor conditions; fire possible under wind changes."
    )
else:
    st.error(
        "🔴 **High** — Severe fire behaviour likely; extreme caution advised."
    )

# Optional: show the full feature vector so users can verify inputs
with st.expander("Show full feature vector (debug)"):
    st.dataframe(
        pd.DataFrame([user_inputs], index=["input"]).T.rename(columns={"input": "value"}),
        use_container_width=True,
    )
