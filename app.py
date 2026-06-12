"""
app.py — Wooroloo Bushfire Severity Predictor (Streamlit UI)

Architecture:
  - Section 1: Narrative intro + Plotly scatter map of field measurements
  - Section 2: Sidebar simulation controls for 6 key environmental inputs
  - Section 3: Prediction display using the pre-trained RandomForest/XGBoost classifier

No training occurs here. The model is loaded from disk (champion_model.joblib).
"""

from __future__ import annotations

import json
import sys
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure src/ is importable when running via `streamlit run app.py`
_PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Import the authoritative feature contract from the ML engine — never redefine it here.
from src.ml_engine import CLASS_NAMES, FEATURE_MAPPING
from src.data_pipeline import load_and_audit_data

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# The 6 sidebar-exposed features (friendly name → sidebar label & widget config)
SIDEBAR_FEATURES: list[str] = [
    "Elevation",
    "SDI",
    "Aspect",
    "Slope",
    "Humidity",
    "WindSpeed",
]

# Human-readable descriptions for each predicted class
CLASS_DESCRIPTIONS: dict[int, dict[str, str]] = {
    0: {"label": "No Risk",       "detail": "Conditions do not support fire spread."},
    1: {"label": "Low Risk",      "detail": "Conditions unlikely to support severe fire spread."},
    2: {"label": "Moderate Risk", "detail": "Monitor conditions; fire possible under wind changes."},
    3: {"label": "High Risk",     "detail": "Severe fire behaviour likely; extreme caution advised."},
}

# Colours for the map — match RF_RBRcat integer categories 0–3
SEVERITY_COLOURS: dict[int, str] = {0: "#4CAF50", 1: "#FFC107", 2: "#FF5722", 3: "#B71C1C"}

# --------------------------------------------------------------------------- #
# Cached resource loaders
# --------------------------------------------------------------------------- #

@st.cache_resource
def load_model() -> Any:
    """Load the pre-trained classifier once and pin it in Streamlit's resource cache.

    Using cache_resource (not cache_data) because joblib models are large mutable
    objects that should not be serialised/hashed by Streamlit on every rerun.
    """
    return joblib.load("models/champion_model.joblib")


@st.cache_data
def load_schema() -> list[str]:
    """Load the ordered list of CSV column names the model was trained on.

    The order MUST match exactly what was passed to model.fit() — any mismatch
    would silently produce wrong predictions.
    """
    with open("models/champion_model.schema.json") as f:
        data = json.load(f)
    # schema file stores CSV column names under 'input_columns'
    return data["input_columns"]


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load and clean the field-measurement dataset.

    Heavy I/O is cached so the CSV is only parsed once per Streamlit session.
    """
    df, _ = load_and_audit_data("data/WF_Data_V3.csv")
    return df


# --------------------------------------------------------------------------- #
# Helper: compute dataset medians keyed by CSV column name
# --------------------------------------------------------------------------- #

def compute_csv_medians(df: pd.DataFrame) -> dict[str, float]:
    """Return median of each CSV column that the model uses.

    We use medians (not means) because fire-weather data can be skewed by
    extreme events; medians are a more robust central-tendency estimate.
    """
    medians: dict[str, float] = {}
    for _friendly, csv_col in FEATURE_MAPPING.items():
        if csv_col in df.columns:
            medians[csv_col] = float(df[csv_col].median())
    return medians


# --------------------------------------------------------------------------- #
# Helper: reverse-map friendly → CSV column name for the 6 sidebar features
# --------------------------------------------------------------------------- #

def build_feature_vector(
    user_inputs_friendly: dict[str, float],
    csv_medians: dict[str, float],
    schema_csv_cols: list[str],
) -> np.ndarray:
    """Assemble the 16-element feature vector in the exact schema order.

    The model was trained with features ordered as in schema_csv_cols.
    We fill sidebar-supplied values first; everything else falls back to the
    dataset median so the vector is always complete.

    Args:
        user_inputs_friendly: 6 user-provided values keyed by FRIENDLY name.
        csv_medians: Median of every model feature, keyed by CSV column name.
        schema_csv_cols: Ordered list of CSV column names from the model schema.

    Returns:
        1-D numpy array of shape (16,) ready for model.predict().
    """
    # Build a lookup: CSV column name → user-supplied value (if any)
    user_csv: dict[str, float] = {}
    for friendly_name, value in user_inputs_friendly.items():
        csv_col = FEATURE_MAPPING.get(friendly_name)
        if csv_col:
            user_csv[csv_col] = value

    # Walk schema order; prefer user value, fall back to median
    vector: list[float] = [
        user_csv.get(col, csv_medians.get(col, 0.0))
        for col in schema_csv_cols
    ]
    return np.array(vector, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #

def main() -> None:
    st.set_page_config(
        page_title="Wooroloo Bushfire Severity Predictor",
        page_icon="🌲",
        layout="wide",
    )

    # ------------------------------------------------------------------ #
    # Load all assets upfront
    # ------------------------------------------------------------------ #
    model = load_model()
    schema_csv_cols: list[str] = load_schema()   # CSV column names, in model order
    df: pd.DataFrame = load_data()
    csv_medians: dict[str, float] = compute_csv_medians(df)

    # ====================================================================
    # SECTION 1 — Narrative + Map
    # ====================================================================
    st.title("🌲 Wooroloo Bushfire Severity Predictor")

    st.markdown(
        """
        The **2021 Wooroloo bushfire** burned through the Perth Hills region of Western
        Australia in February 2021, destroying over 86 structures and scorching roughly
        10,900 hectares of bushland. This tool uses a machine-learning classifier trained
        on field measurements (topography, vegetation, fuel load, and live weather) to
        estimate the **Relativized Burn Ratio (RBR)** severity class at any simulated
        location. Use the sidebar to adjust environmental conditions and observe how the
        predicted severity responds.
        """
    )

    # The map colours each measurement point by its recorded burn-severity category.
    # RF_RBRcat contains integers 0–3 matching CLASS_NAMES; we cast to string so
    # Plotly treats it as a categorical (discrete) colour scale.
    map_df = df[["POINT_X", "POINT_Y", "RF_RBRcat"]].copy()
    map_df["Severity"] = map_df["RF_RBRcat"].map(
        {i: CLASS_NAMES[i] for i in range(len(CLASS_NAMES))}
    )

    colour_map: dict[str, str] = {
        CLASS_NAMES[i]: SEVERITY_COLOURS[i] for i in range(len(CLASS_NAMES))
    }

    fig = px.scatter_mapbox(
        map_df,
        lat="POINT_Y",
        lon="POINT_X",
        color="Severity",
        color_discrete_map=colour_map,
        category_orders={"Severity": CLASS_NAMES},
        mapbox_style="open-street-map",   # no API key required
        zoom=10,
        height=500,
        title="Field Measurement Locations — Burn Severity (RF_RBRcat)",
        hover_data={"POINT_X": True, "POINT_Y": True},
    )
    fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig, use_container_width=True)

    # ====================================================================
    # SECTION 2 — Sidebar simulation controls
    # ====================================================================
    st.sidebar.header("Simulation Controls")
    st.sidebar.markdown(
        "Adjust the six key environmental parameters. All other features default "
        "to their dataset medians."
    )

    # --- Elevation ---
    elevation: float = float(
        st.sidebar.slider(
            "Elevation (m)",
            min_value=0,
            max_value=1200,
            value=int(csv_medians.get("Elev", 174)),
            step=1,
            help="Height above sea level. Higher elevations can experience stronger winds.",
        )
    )

    # --- SDI (Structure/Density Index) ---
    sdi: float = st.sidebar.number_input(
        "SDI (Structure Density Index)",
        min_value=0.0,
        step=0.1,
        value=float(round(csv_medians.get("SDI", 188.4), 1)),
        help="A measure of vegetation structure and canopy density.",
    )

    # --- Aspect ---
    aspect: float = float(
        st.sidebar.slider(
            "Aspect (°)",
            min_value=0,
            max_value=360,
            value=int(csv_medians.get("Asp", 204)),
            step=1,
            help="Compass direction the slope faces. North-facing slopes dry out faster.",
        )
    )

    # --- Slope ---
    slope: float = float(
        st.sidebar.slider(
            "Slope (°)",
            min_value=0,
            max_value=90,
            value=int(csv_medians.get("Slope", 8)),
            step=1,
            help="Gradient of the terrain. Steeper slopes accelerate fire spread.",
        )
    )

    # --- Relative Humidity ---
    humidity: float = float(
        st.sidebar.slider(
            "Relative Humidity (%)",
            min_value=0,
            max_value=100,
            value=int(csv_medians.get("RH", 27)),
            step=1,
            help="Lower humidity dries out fuel, increasing fire risk.",
        )
    )

    # --- Wind Speed ---
    wind_speed: float = st.sidebar.number_input(
        "Wind Speed (km/h)",
        min_value=0.0,
        max_value=200.0,
        step=0.5,
        value=float(round(csv_medians.get("WS", 22.2), 1)),
        help="Instantaneous wind speed. Wind is a primary driver of fire behaviour.",
    )

    # --- Input validation ---
    # Validate after all widgets are rendered so Streamlit can draw them first.
    if sdi < 0.0:
        st.sidebar.error("SDI must be >= 0. Please enter a valid value.")
        st.stop()

    if wind_speed > 200.0:
        st.sidebar.error("Wind Speed cannot exceed 200 km/h. Please enter a valid value.")
        st.stop()

    # ====================================================================
    # SECTION 3 — Prediction
    # ====================================================================
    st.header("Burn Severity Prediction")

    # Collect the 6 sidebar-supplied values using the friendly/schema names
    # that FEATURE_MAPPING uses as keys — build_feature_vector handles translation.
    user_inputs_friendly: dict[str, float] = {
        "Elevation": elevation,
        "SDI":       sdi,
        "Aspect":    aspect,
        "Slope":     slope,
        "Humidity":  humidity,
        "WindSpeed": wind_speed,
    }

    # Build the full 16-element feature vector in the schema's column order.
    feature_vector: np.ndarray = build_feature_vector(
        user_inputs_friendly, csv_medians, schema_csv_cols
    )

    # The model expects shape (n_samples, n_features); reshape to (1, 16).
    prediction: int = int(model.predict(feature_vector.reshape(1, -1))[0])

    # Map integer class index to human-readable label and description.
    class_name: str = CLASS_NAMES[prediction]
    class_info: dict[str, str] = CLASS_DESCRIPTIONS[prediction]

    # Display the primary metric prominently.
    col_metric, col_detail = st.columns([1, 2])

    with col_metric:
        st.metric(
            label="Predicted Burn Severity",
            value=class_name,
            delta=class_info["label"],
        )

    with col_detail:
        # Colour-code the info box by severity
        box_colours: dict[int, str] = {0: "green", 1: "orange", 2: "orange", 3: "red"}
        box_colour = box_colours[prediction]
        st.markdown(
            f"<div style='padding:1rem; border-left: 4px solid {SEVERITY_COLOURS[prediction]}; "
            f"background:#f9f9f9; border-radius:4px;'>"
            f"<strong>{class_info['label']}</strong><br>{class_info['detail']}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Show the probability breakdown so users can see model confidence.
    st.subheader("Class Probabilities")
    prob_array: np.ndarray = model.predict_proba(feature_vector.reshape(1, -1))[0]
    prob_df = pd.DataFrame(
        {"Severity Class": CLASS_NAMES, "Probability": prob_array}
    )
    prob_fig = px.bar(
        prob_df,
        x="Severity Class",
        y="Probability",
        color="Severity Class",
        color_discrete_map={CLASS_NAMES[i]: SEVERITY_COLOURS[i] for i in range(4)},
        range_y=[0, 1],
        title="Predicted Class Probabilities",
        text_auto=".2f",
    )
    prob_fig.update_layout(showlegend=False)
    st.plotly_chart(prob_fig, use_container_width=True)

    # Show the feature vector used for transparency / debugging.
    with st.expander("Feature vector used for prediction (all 16 inputs)"):
        vector_df = pd.DataFrame(
            {
                "CSV Column": schema_csv_cols,
                "Value": feature_vector,
                "Source": [
                    "User input" if col in [FEATURE_MAPPING.get(f) for f in SIDEBAR_FEATURES]
                    else "Dataset median"
                    for col in schema_csv_cols
                ],
            }
        )
        st.dataframe(vector_df, use_container_width=True)


if __name__ == "__main__":
    main()
