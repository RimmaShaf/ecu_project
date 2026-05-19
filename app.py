"""
Wooroloo Bushfire Severity Predictor — Production Streamlit Application.

Architecture:
  - Section 1: Narrative
  - Section 2: Sidebar simulation controls with input validation
  - Tab "Simulation": scatter-mapbox with nearest-match highlight + prediction
  - Tab "Model Performance": CV RMSE, per-class RMSE, feature importance, actual-vs-predicted

Training is intentionally absent from this file; the model is loaded
from pre-trained weights in models/bushfire_model.joblib.
"""

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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


@st.cache_data
def load_analysis() -> dict[str, Any]:
    """Load pre-computed stratified analysis results (RMSE + feature importances)."""
    with open("models/analysis_results.json") as f:
        return json.load(f)


@st.cache_data
def compute_dataset_predictions() -> pd.DataFrame:
    """Run inference on the full dataset for actual-vs-predicted diagnostics.

    This is inference only — no retraining occurs here.
    Note: R² computed on this output is in-sample; use CV RMSE for unbiased estimates.
    """
    df = load_data()
    schema = load_schema()
    model = load_model()
    preds = model.predict(df[schema].values)
    result = df[["POINT_X", "POINT_Y", "RBR_F1", "RF_RBR"]].copy()
    result = result.rename(columns={"POINT_X": "lon", "POINT_Y": "lat", "RBR_F1": "actual"})
    result["predicted"] = preds
    result["residual"] = result["actual"] - result["predicted"]
    return result


# ---------------------------------------------------------------------------
# Section 1 — Narrative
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


# ---------------------------------------------------------------------------
# Section 2 — Sidebar Simulation Controls
# ---------------------------------------------------------------------------

st.sidebar.header("Simulation Controls")
st.sidebar.markdown("Adjust environmental conditions to simulate a prediction scenario.")

elevation: int = st.sidebar.slider(
    "Elevation (m)", min_value=0, max_value=1200, value=300, step=10,
    help="Terrain elevation above sea level.",
)

sdi: float = st.sidebar.number_input(
    "SDI (Soil Dryness Index)", min_value=0.0, value=50.0, step=0.1,
    help="Higher values indicate drier soil conditions.",
)

aspect: int = st.sidebar.slider(
    "Aspect (°)", min_value=0, max_value=360, value=180, step=1,
    help="Compass bearing of the slope face (0 = North).",
)

slope: int = st.sidebar.slider(
    "Slope (°)", min_value=0, max_value=90, value=10, step=1,
    help="Steepness of terrain in degrees.",
)

temperature: float = st.sidebar.slider(
    "Temperature (°C)", min_value=-5, max_value=50, value=30, step=1,
    help="Ambient air temperature at acquisition time.",
)

wind_speed: float = st.sidebar.number_input(
    "Wind Speed (km/h)", min_value=0.0, max_value=200.0, value=20.0, step=1.0,
    help="Surface wind speed in km/h.",
)

# Guard against physically impossible values before inference
if sdi < 0:
    st.sidebar.error("SDI cannot be negative.")
    st.stop()

if wind_speed > 200:
    st.sidebar.error("Wind speed exceeds plausible range.")
    st.stop()


# ---------------------------------------------------------------------------
# Inference — run before tab rendering so both tabs can reference results
# ---------------------------------------------------------------------------

schema: list[str] = load_schema()

user_inputs: dict[str, Any] = {
    "TPI": 0.0,       # not exposed in UI — neutral placeholder
    "TWI": 0.0,       # not exposed in UI — neutral placeholder
    "Slope": float(slope),
    "Asp_C": float(aspect),
    "Elev": float(elevation),
    "YSLB": 0.0,      # Years Since Last Burn — not exposed in UI
    "WS": wind_speed,
    "WSA": wind_speed,   # Wind Speed Anomaly — approximated from wind speed
    "WDC": 0.0,       # Wind Direction Cosine — not exposed in UI
    "WDAC": 0.0,      # Wind Direction Anomaly Cosine — not exposed in UI
    "KBDI": 0.0,      # Keetch-Byram Drought Index — not exposed in UI
    "AT": temperature,
    "DPT": 0.0,       # Dew Point Temperature — not exposed in UI
    "RH": 0.0,        # Relative Humidity — not exposed in UI
    "WBT": 0.0,       # Wet Bulb Temperature — not exposed in UI
    "SDI": sdi,
}

# Build the feature vector in schema order — order must precisely match training
feature_vector: np.ndarray = np.array([[user_inputs[feat] for feat in schema]])

model: RandomForestRegressor = load_model()
prediction: float = float(model.predict(feature_vector)[0])

# ── Nearest-neighbour lookup ─────────────────────────────────────────────────
# Find the dataset point most similar to the user's input across UI-exposed
# features only (hidden features are zero in both query and dataset — excluding
# them avoids artificially inflating distances for omitted dimensions).
df: pd.DataFrame = load_data()
UI_FEATURES: list[str] = ["Slope", "Asp_C", "Elev", "WS", "AT", "SDI"]
ui_vals = np.array([[user_inputs[f] for f in UI_FEATURES]])
df_ui = df[UI_FEATURES].values

# Min-max normalise so high-magnitude features (e.g. Elev) don't dominate
col_min = df_ui.min(axis=0)
col_range = df_ui.max(axis=0) - col_min
col_range[col_range == 0] = 1  # guard against constant columns
ui_norm = (ui_vals - col_min) / col_range
df_norm = (df_ui - col_min) / col_range

distances = np.linalg.norm(df_norm - ui_norm, axis=1)
nn_idx: int = int(np.argmin(distances))
nn_row = df.iloc[nn_idx]
nn_actual_rbr: float = float(nn_row["RBR_F1"])
nn_lat: float = float(nn_row["POINT_Y"])
nn_lon: float = float(nn_row["POINT_X"])
nn_class: int = int(nn_row["RF_RBR"])

CLASS_LABELS: dict[int, str] = {0: "Unburnt", 1: "Low", 2: "Medium", 3: "High"}


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_sim, tab_perf = st.tabs(["Simulation", "Model Performance"])


# ── Tab 1: Simulation ────────────────────────────────────────────────────────

with tab_sim:

    df_map: pd.DataFrame = df.rename(columns={"POINT_X": "lon", "POINT_Y": "lat"})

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

    # Overlay the nearest-neighbour as a large magenta circle with white border.
    # symbol="star" uses Maki icons which are unreliable across plotly versions;
    # a plain oversized circle with a contrasting border is universally rendered.
    fig_map.add_trace(
        go.Scattermapbox(
            lat=[nn_lat],
            lon=[nn_lon],
            mode="markers+text",
            marker=dict(
                size=22,
                color="#FF00FF",        # magenta — stands out against the YlOrRd palette
                opacity=1.0,
            ),
            text=["★ Match"],
            textposition="top right",
            textfont=dict(size=13, color="#FF00FF"),
            name="Closest Historical Match",
            hovertemplate=(
                "<b>Closest Historical Match</b><br>"
                f"Actual RBR: {nn_actual_rbr:.3f}<br>"
                f"Class: {CLASS_LABELS.get(nn_class, 'Unknown')}<br>"
                f"Lat: {nn_lat:.4f}  Lon: {nn_lon:.4f}"
                "<extra></extra>"
            ),
        )
    )
    fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0}, height=500)
    st.plotly_chart(fig_map, use_container_width=True)

    st.divider()
    st.subheader("Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Predicted RBR", f"{prediction:.3f}")

    with col2:
        # Delta shows how far the prediction sits from the nearest real outcome
        st.metric(
            "Actual RBR — Closest Match",
            f"{nn_actual_rbr:.3f}",
            delta=f"{prediction - nn_actual_rbr:+.3f} (pred − actual)",
            delta_color="inverse",
        )

    with col3:
        st.metric("Nearest Match Class", CLASS_LABELS.get(nn_class, "Unknown"))

    # Dynamic risk classification based on RBR thresholds
    if prediction < 0.3:
        risk_level, risk_color, risk_detail = (
            "Low Risk", "green",
            "Conditions suggest minimal fire spread or burn intensity.",
        )
    elif prediction <= 0.6:
        risk_level, risk_color, risk_detail = (
            "Moderate Risk", "orange",
            "Conditions favour moderate burn severity — elevated caution advised.",
        )
    else:
        risk_level, risk_color, risk_detail = (
            "High Risk", "red",
            "Conditions indicate high burn severity — extreme caution required.",
        )

    st.markdown(
        f"**Risk Classification:** :{risk_color}[{risk_level}]  \n{risk_detail}"
    )

    st.caption(
        "Model: RandomForestRegressor trained on ECU Dataset 140 (Wooroloo Bushfire Severity). "
        "Features not exposed in the sidebar are held at neutral/zero values. "
        "★ Closest match found by nearest-neighbour search across the six UI-exposed features."
    )


# ── Tab 2: Model Performance ─────────────────────────────────────────────────

with tab_perf:
    st.subheader("Random Forest — Model Performance")

    analysis = load_analysis()

    # ── Cross-validated RMSE — top-level summary ──────────────────────────────
    st.markdown("#### 10-Fold Cross-Validated RMSE — Full Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("All Features", f"{analysis['full_dataset']['all']['rmse']:.4f}")
    c2.metric("Environmental Only", f"{analysis['full_dataset']['env']['rmse']:.4f}")
    c3.metric("Meteorological Only", f"{analysis['full_dataset']['met']['rmse']:.4f}")

    st.divider()

    # ── Per-class RMSE comparison ─────────────────────────────────────────────
    st.markdown("#### RMSE by Burn Severity Class (All Features, CV)")
    class_rows = [
        {"Class": cls_name, "n": cls_data["n"], "RMSE": cls_data["all"]["rmse"]}
        for cls_name, cls_data in analysis["classes"].items()
    ]
    df_class = pd.DataFrame(class_rows)
    fig_class = px.bar(
        df_class, x="Class", y="RMSE", color="Class", text="RMSE",
        hover_data={"n": True},
        title="Cross-Validated RMSE per Burn Severity Class",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_class.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig_class.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig_class, use_container_width=True)

    st.divider()

    # ── Feature importance ────────────────────────────────────────────────────
    st.markdown("#### Feature Importance — Full Dataset, All Features")
    importances = analysis["full_dataset"]["all"]["feature_importance"]
    df_imp = (
        pd.DataFrame([{"Feature": k, "Importance": v} for k, v in importances.items()])
        .sort_values("Importance", ascending=True)
    )
    fig_imp = px.bar(
        df_imp, x="Importance", y="Feature", orientation="h",
        title="Mean Decrease in Impurity (MDI) — Feature Importance",
        color="Importance", color_continuous_scale="Blues",
    )
    fig_imp.update_layout(height=460, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()

    # ── Actual vs Predicted scatter ───────────────────────────────────────────
    st.markdown("#### Actual vs. Predicted — Full Dataset Inference")
    df_pred = compute_dataset_predictions()

    axis_max = float(max(df_pred["actual"].max(), df_pred["predicted"].max())) * 1.05
    fig_avp = px.scatter(
        df_pred,
        x="actual",
        y="predicted",
        color="residual",
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        labels={
            "actual": "Actual RBR",
            "predicted": "Predicted RBR",
            "residual": "Residual (actual − pred)",
        },
        title="Actual vs. Predicted Burn Severity (RBR)",
        opacity=0.6,
    )
    # Perfect-prediction reference line (y = x)
    fig_avp.add_shape(
        type="line", x0=0, y0=0, x1=axis_max, y1=axis_max,
        line=dict(color="black", dash="dash", width=1),
    )
    fig_avp.update_layout(height=460)
    st.plotly_chart(fig_avp, use_container_width=True)

    # In-sample R²
    ss_res = float(((df_pred["actual"] - df_pred["predicted"]) ** 2).sum())
    ss_tot = float(((df_pred["actual"] - df_pred["actual"].mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot
    st.metric("R² (in-sample, full dataset)", f"{r2:.4f}")
    st.caption(
        "R² is computed on the training data and will be optimistically high. "
        "Use the cross-validated RMSE above for an unbiased performance estimate."
    )
