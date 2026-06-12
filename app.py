"""Streamlit app: Wooroloo Bushfire Severity Explorer.

Loads the pre-trained random forest from models/ (training happens only in
src/ml_engine.py, never here) and lets the user explore the fire ground,
see what drives burn severity, and run what-if severity predictions.

Run with:  streamlit run app.py
"""

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

from src.data_pipeline import FEATURES, SEVERITY_ORDER, TARGET, load_data
from src.ml_engine import MODEL_PATH, feature_importances

st.set_page_config(page_title="Wooroloo Bushfire Severity", page_icon="🔥", layout="wide")

SEVERITY_COLORS: dict[str, str] = {
    "Unburnt": "#2e7d32",
    "Low": "#fdd835",
    "Moderate": "#fb8c00",
    "High": "#d32f2f",
}

# Human-readable labels for the model features, used in charts and sliders.
FEATURE_LABELS: dict[str, str] = {
    "TPI": "Topographic Position Index",
    "TWI": "Topographic Wetness Index",
    "Slope": "Slope (°)",
    "Asp_C": "Aspect (cosine, northness)",
    "Elev": "Elevation (m)",
    "YSLB": "Years Since Last Burn",
    "KBDI": "Keetch-Byram Drought Index",
    "SDI": "Soil Dryness Index",
    "WS": "Wind Speed",
    "WSA": "Wind Speed Aloft",
    "WDC": "Wind Direction (cosine)",
    "WDAC": "Wind Direction Aloft (cosine)",
    "AT": "Air Temperature (°C)",
    "DPT": "Dew Point (°C)",
    "RH": "Relative Humidity (%)",
    "WBT": "Wet Bulb Temperature (°C)",
}


@st.cache_data
def get_data() -> pd.DataFrame:
    """Load the dataset once per session; reruns reuse the cached copy."""
    return load_data()


@st.cache_resource
def get_model() -> RandomForestRegressor:
    """Load the pre-trained forest once; never retrain inside the app."""
    return joblib.load(MODEL_PATH)


def severity_label(rbr: float, df: pd.DataFrame) -> str:
    """Map a predicted RBR value to the nearest observed severity class."""
    class_means: pd.Series = df.groupby("RF_RBRcat")[TARGET].mean()
    return str((class_means - rbr).abs().idxmin())


def render_map_tab(df: pd.DataFrame) -> None:
    st.subheader("Burn severity across the fire ground")
    st.caption(
        "1,000 field-sampled points from the February 2021 Wooroloo bushfire "
        "(~10,900 ha, Perth Hills, WA). Colour shows satellite-derived burn "
        "severity class."
    )

    color_by: str = st.radio(
        "Colour points by", ["Severity class", "Severity value (RBR)"],
        horizontal=True,
    )
    if color_by == "Severity class":
        fig = px.scatter_map(
            df, lat="POINT_Y", lon="POINT_X",
            color="RF_RBRcat",
            color_discrete_map=SEVERITY_COLORS,
            category_orders={"RF_RBRcat": SEVERITY_ORDER},
            hover_data={TARGET: ":.3f", "Elev": ":.0f", "Slope": ":.1f"},
            zoom=11, height=600,
        )
    else:
        fig = px.scatter_map(
            df, lat="POINT_Y", lon="POINT_X",
            color=TARGET,
            color_continuous_scale="YlOrRd",
            hover_data={TARGET: ":.3f", "Elev": ":.0f", "Slope": ":.1f"},
            zoom=11, height=600,
        )
    fig.update_layout(map_style="open-street-map", margin={"l": 0, "r": 0, "t": 0, "b": 0})
    st.plotly_chart(fig, width="stretch")

    counts = df["RF_RBRcat"].value_counts()
    cols = st.columns(len(SEVERITY_ORDER))
    for col, cls in zip(cols, SEVERITY_ORDER):
        col.metric(cls, f"{counts.get(cls, 0)} pts")


def render_insights_tab(df: pd.DataFrame, model: RandomForestRegressor) -> None:
    st.subheader("What drives burn severity?")

    left, right = st.columns(2)

    with left:
        imp = feature_importances(model)
        imp["label"] = imp["feature"].map(FEATURE_LABELS)
        fig_imp = px.bar(
            imp, x="importance", y="label", orientation="h",
            labels={"importance": "Importance", "label": ""},
            height=500,
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_imp, width="stretch")
        st.caption(
            "Random-forest feature importance. Terrain (elevation, slope, "
            "aspect) and dryness (relative humidity, soil dryness) lead."
        )

    with right:
        feature: str = st.selectbox(
            "Plot severity against",
            FEATURES,
            format_func=lambda f: FEATURE_LABELS[f],
        )
        fig_sc = px.scatter(
            df, x=feature, y=TARGET,
            color="RF_RBRcat",
            color_discrete_map=SEVERITY_COLORS,
            category_orders={"RF_RBRcat": SEVERITY_ORDER},
            labels={feature: FEATURE_LABELS[feature], TARGET: "Burn severity (RBR)"},
            height=500,
        )
        st.plotly_chart(fig_sc, width="stretch")

    st.info(
        "**Honest model card:** point-level severity in a single fire is "
        "noisy — the model explains ~14% of variance (5-fold CV R² = 0.144, "
        "RMSE 0.168 vs 0.182 for always predicting the mean). The Wooroloo "
        "fire burned under extreme, fairly uniform fire weather, so most "
        "point-to-point variation comes from fine-scale factors the dataset "
        "doesn't capture. Treat predictions as indicative, not operational."
    )


def render_predictor_tab(df: pd.DataFrame, model: RandomForestRegressor) -> None:
    st.subheader("What-if severity predictor")
    st.caption(
        "Set conditions for a hypothetical point on the fire ground. Sliders "
        "default to the dataset median and span the observed range."
    )

    inputs: dict[str, float] = {}
    cols = st.columns(4)
    for i, feature in enumerate(FEATURES):
        series = df[feature]
        with cols[i % 4]:
            inputs[feature] = st.slider(
                FEATURE_LABELS[feature],
                min_value=float(series.min()),
                max_value=float(series.max()),
                value=float(series.median()),
            )

    # Build the input row in the exact column order used during training —
    # the forest only knows features by position.
    X_new = pd.DataFrame([inputs], columns=FEATURES)
    prediction: float = float(model.predict(X_new)[0])
    predicted_class: str = severity_label(prediction, df)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted severity (RBR)", f"{prediction:.3f}")
    m2.metric("Nearest severity class", predicted_class)
    m3.metric(
        "Percentile vs observed points",
        f"{(df[TARGET] < prediction).mean():.0%}",
    )

    fig_hist = px.histogram(
        df, x=TARGET, nbins=40,
        labels={TARGET: "Burn severity (RBR)"},
        height=300,
    )
    fig_hist.add_vline(x=prediction, line_color="#d32f2f", line_width=3,
                       annotation_text="prediction")
    st.plotly_chart(fig_hist, width="stretch")


def main() -> None:
    st.title("🔥 Wooroloo Bushfire Severity Explorer")
    st.markdown(
        "ECU Dataset 140 — 1,000 sample points from the 2021 Wooroloo "
        "bushfire, with a random-forest model of burn severity (RBR)."
    )

    df = get_data()
    model = get_model()

    tab_map, tab_insights, tab_predict = st.tabs(
        ["🗺️ Fire Map", "📊 Severity Drivers", "🎯 What-if Predictor"]
    )
    with tab_map:
        render_map_tab(df)
    with tab_insights:
        render_insights_tab(df, model)
    with tab_predict:
        render_predictor_tab(df, model)


if __name__ == "__main__":
    main()
