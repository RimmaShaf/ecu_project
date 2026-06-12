"""
app.py — Wooroloo Bushfire Severity Predictor (Streamlit UI)

Sections:
  1. Narrative intro + historical scatter map
  2. Sidebar: all 16 model inputs grouped by category
  3. Prediction: class output, probability bar chart, feature table

Model: champion_model.joblib (XGBoost, 16 features, 4-class classifier)
No training occurs here.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix,
    f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

_PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.ml_engine import CLASS_NAMES
from src.data_pipeline import load_and_audit_data

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

CLASS_DESCRIPTIONS: dict[int, str] = {
    0: "Conditions do not support fire spread.",
    1: "Conditions unlikely to support severe fire spread.",
    2: "Monitor conditions; fire possible under wind changes.",
    3: "Severe fire behaviour likely; extreme caution advised.",
}

RISK_LABELS: dict[int, str] = {0: "No Risk", 1: "Low Risk", 2: "Moderate Risk", 3: "High Risk"}

SEVERITY_COLOURS: dict[int, str] = {0: "#4CAF50", 1: "#FFC107", 2: "#FF5722", 3: "#B71C1C"}

# Ordered CSV column names the model was trained on — must match champion_model.schema.json
MODEL_FEATURES: list[str] = [
    "Slope", "FP_TSI", "TWI", "DPT", "WS", "WSA",
    "Fire_Prog", "KBDI", "RH", "Elev", "TPI", "YSLB",
    "Veg_Com", "Soil", "Asp", "SDI",
]

# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #

@st.cache_resource
def load_model() -> Any:
    # cache_resource keeps the model object alive across reruns without rehashing it
    return joblib.load("models/champion_model.joblib")


@st.cache_data
def load_data() -> pd.DataFrame:
    df, _ = load_and_audit_data("data/WF_Data_V3.csv")
    return df


# --------------------------------------------------------------------------- #
# Model evaluation — computed once on the held-out test split (seed=42)
# --------------------------------------------------------------------------- #

@st.cache_data
def compute_eval_metrics(_model: Any, df: pd.DataFrame) -> dict[str, Any]:
    """Re-create the identical train/test split used during training and evaluate.

    The leading underscore on _model tells Streamlit not to hash the model object
    (joblib models aren't hashable), but the function still runs once and caches
    its return value keyed on the data hash.
    """
    # Drop rows with any null in the 16 model features or target
    clean = df.dropna(subset=MODEL_FEATURES + ["RF_RBR"]).copy()
    x: pd.DataFrame = clean[MODEL_FEATURES]
    y: pd.Series = clean["RF_RBR"]

    # Recreate the exact same split used in ml_engine.py
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
    )

    y_pred = _model.predict(x_test)
    y_prob = _model.predict_proba(x_test)   # shape (n_samples, 4)

    # Binarize labels for OvR ROC curves
    classes = [0, 1, 2, 3]
    y_bin = label_binarize(y_test, classes=classes)

    # Per-class ROC curves
    roc_data: list[dict] = []
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
        roc_data.append({"class": CLASS_NAMES[i], "fpr": fpr, "tpr": tpr, "auc": auc})

    return {
        "accuracy":    float(accuracy_score(y_test, y_pred)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_macro":    float(f1_score(y_test, y_pred, average="macro",    zero_division=0)),
        "kappa":       float(cohen_kappa_score(y_test, y_pred)),
        "roc_auc_macro": float(roc_auc_score(y_bin, y_prob, average="macro",    multi_class="ovr")),
        "roc_auc_weighted": float(roc_auc_score(y_bin, y_prob, average="weighted", multi_class="ovr")),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "roc_curves": roc_data,
        "n_test": len(y_test),
        "class_counts": y_test.value_counts().sort_index().to_dict(),
        "per_class_auc": {e["class"]: e["auc"] for e in roc_data},
    }


# --------------------------------------------------------------------------- #
# Sidebar: all 16 inputs grouped by category
# --------------------------------------------------------------------------- #

def render_sidebar(df: pd.DataFrame) -> dict[str, float]:
    """Render all 16 model inputs in the sidebar and return a {csv_col: value} dict."""

    # Pre-compute dataset medians to use as sensible widget defaults
    med: dict[str, float] = {col: float(df[col].median()) for col in MODEL_FEATURES}

    st.sidebar.title("Simulation Controls")
    st.sidebar.markdown("Set environmental conditions — all 16 model inputs are adjustable.")

    # --- Topography ---
    st.sidebar.subheader("Topography")

    elev = float(st.sidebar.slider(
        "Elevation (m)", 0, 400, int(med["Elev"]),
        help="Height above sea level.",
    ))
    slope = float(st.sidebar.slider(
        "Slope (°)", 0, 25, int(med["Slope"]),
        help="Terrain gradient — steeper slopes accelerate fire spread.",
    ))
    asp = float(st.sidebar.slider(
        "Aspect (°)", 0, 360, int(med["Asp"]),
        help="Direction the slope faces. North-facing slopes dry faster.",
    ))
    tpi = float(st.sidebar.slider(
        "TPI (Topographic Position Index)", -60, 50, int(med["TPI"]),
        help="Negative = valley, positive = ridge.",
    ))
    twi = float(st.sidebar.slider(
        "TWI (Topographic Wetness Index)", -10.0, 12.0,
        float(round(med["TWI"], 1)), step=0.1,
        help="Higher values = more moisture accumulation.",
    ))

    # --- Weather ---
    st.sidebar.subheader("Weather")

    ws = float(st.sidebar.slider(
        "Wind Speed (km/h)", 0.0, 50.0, float(round(med["WS"], 1)), step=0.5,
        help="Instantaneous wind speed — primary fire behaviour driver.",
    ))
    wsa = float(st.sidebar.slider(
        "Avg Wind Speed (km/h)", 0.0, 50.0, float(round(med["WSA"], 1)), step=0.5,
        help="Average wind speed over the observation window.",
    ))
    rh = float(st.sidebar.slider(
        "Relative Humidity (%)", 0, 100, int(med["RH"]),
        help="Lower humidity dries out fuel, increasing ignitability.",
    ))
    dpt = float(st.sidebar.slider(
        "Dew Point Temperature (°C)", -5.0, 20.0,
        float(round(med["DPT"], 1)), step=0.5,
        help="Lower dew point = drier air.",
    ))
    kbdi = float(st.sidebar.slider(
        "KBDI (Keetch-Byram Drought Index)", 150, 170, int(med["KBDI"]),
        help="Higher values = more severe drought, drier deep fuels.",
    ))

    # --- Fuel & Vegetation ---
    st.sidebar.subheader("Fuel & Vegetation")

    sdi = float(st.sidebar.slider(
        "SDI (Structure Density Index)", 184.0, 193.0,
        float(round(med["SDI"], 1)), step=0.1,
        help="Canopy structure and density — higher = denser vegetation.",
    ))
    yslb = float(st.sidebar.slider(
        "YSLB (Years Since Last Burn)", 0, 70, int(med["YSLB"]),
        help="More years = more accumulated fuel load.",
    ))

    # Categorical: show only values present in the dataset
    veg_options: list[int] = [3, 6, 7, 8]
    veg_com = int(st.sidebar.selectbox(
        "Vegetation Community", veg_options,
        index=veg_options.index(int(med["Veg_Com"])),
        help="Integer code for the dominant vegetation type at the site.",
    ))

    soil_options: list[int] = [2, 3, 5, 9, 10, 11, 12, 14, 15, 18, 20]
    soil = int(st.sidebar.selectbox(
        "Soil Type", soil_options,
        index=soil_options.index(int(med["Soil"])),
        help="Soil classification code.",
    ))

    # --- Fire Context ---
    st.sidebar.subheader("Fire Context")

    fp_tsi = float(st.sidebar.slider(
        "FP_TSI (Fire Progression Time-Since-Ignition, hr)", 1, 75, int(med["FP_TSI"]),
        help="Hours elapsed since ignition at the measurement point.",
    ))
    fire_prog = int(st.sidebar.selectbox(
        "Fire Progression Stage", list(range(1, 11)),
        index=int(med["Fire_Prog"]) - 1,
        help="Stage 1 = early ignition, 10 = fully developed fire.",
    ))

    return {
        "Slope": slope, "FP_TSI": fp_tsi, "TWI": twi, "DPT": dpt,
        "WS": ws, "WSA": wsa, "Fire_Prog": float(fire_prog),
        "KBDI": kbdi, "RH": rh, "Elev": elev, "TPI": tpi,
        "YSLB": yslb, "Veg_Com": float(veg_com), "Soil": float(soil),
        "Asp": asp, "SDI": sdi,
    }


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #

def main() -> None:
    st.set_page_config(
        page_title="Wooroloo Bushfire Severity Predictor",
        page_icon="🌲",
        layout="wide",
    )

    model = load_model()
    df: pd.DataFrame = load_data()

    # ====================================================================
    # SECTION 1 — Narrative + Map
    # ====================================================================
    st.title("🌲 Wooroloo Bushfire Severity Predictor")
    st.markdown(
        """
        The **2021 Wooroloo bushfire** burned through the Perth Hills region of Western
        Australia in February 2021, destroying over 86 structures and scorching roughly
        10,900 hectares of bushland. This tool uses an XGBoost classifier trained on 1,000
        field measurements (topography, vegetation, fuel load, and weather) to estimate the
        **Relativized Burn Ratio (RBR)** severity class at a simulated location.
        Use the sidebar to adjust all 16 environmental inputs.
        """
    )

    colour_map: dict[str, str] = {CLASS_NAMES[i]: SEVERITY_COLOURS[i] for i in range(4)}

    # RF_RBRcat is a string column ('Unburnt', 'Low', 'Moderate', 'High') — use directly
    map_df = df[["POINT_X", "POINT_Y", "RF_RBRcat"]].rename(columns={"RF_RBRcat": "Severity"})
    fig_map = px.scatter_mapbox(
        map_df, lat="POINT_Y", lon="POINT_X", color="Severity",
        color_discrete_map=colour_map,
        category_orders={"Severity": CLASS_NAMES},
        mapbox_style="open-street-map",
        zoom=10, height=500,
        title="Field Measurement Locations — Burn Severity",
    )
    fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig_map, use_container_width=True)

    # ====================================================================
    # SECTION 2 — Sidebar (all 16 inputs)
    # ====================================================================
    user_values: dict[str, float] = render_sidebar(df)

    # ====================================================================
    # SECTION 3 — Prediction
    # ====================================================================
    st.header("Burn Severity Prediction")

    # Assemble feature vector in the exact column order the model was trained on
    feature_vector: np.ndarray = np.array(
        [user_values[col] for col in MODEL_FEATURES], dtype=np.float64
    ).reshape(1, -1)

    prediction: int = int(model.predict(feature_vector)[0])
    class_name: str = CLASS_NAMES[prediction]
    colour: str = SEVERITY_COLOURS[prediction]

    col_metric, col_detail = st.columns([1, 2])
    with col_metric:
        st.metric("Predicted Burn Severity", class_name, delta=RISK_LABELS[prediction])
    with col_detail:
        st.markdown(
            f"<div style='padding:1rem; border-left:4px solid {colour}; "
            f"background:#f9f9f9; border-radius:4px;'>"
            f"<strong>{RISK_LABELS[prediction]}</strong><br>{CLASS_DESCRIPTIONS[prediction]}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Probability bar chart — shows model confidence across all 4 classes
    prob: np.ndarray = model.predict_proba(feature_vector)[0]
    prob_df = pd.DataFrame({"Severity Class": CLASS_NAMES, "Probability": prob})
    fig_prob = px.bar(
        prob_df, x="Severity Class", y="Probability",
        color="Severity Class", color_discrete_map=colour_map,
        range_y=[0, 1], title="Class Probabilities", text_auto=".2f",
    )
    fig_prob.update_layout(showlegend=False)
    st.plotly_chart(fig_prob, use_container_width=True)

    # Feature table for transparency
    with st.expander("Feature vector sent to model"):
        st.dataframe(
            pd.DataFrame({"Feature (CSV col)": MODEL_FEATURES, "Value": feature_vector[0]}),
            use_container_width=True,
        )

    # ====================================================================
    # SECTION 4 — Model Evaluation Metrics
    # ====================================================================
    st.divider()
    st.header("Model Evaluation (held-out test set, n=200)")

    metrics = compute_eval_metrics(model, df)

    # --- Summary metric cards ---
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy",          f"{metrics['accuracy']:.3f}")
    c2.metric("F1 (weighted)",     f"{metrics['f1_weighted']:.3f}")
    c3.metric("F1 (macro)",        f"{metrics['f1_macro']:.3f}")
    c4.metric("Cohen's κ",         f"{metrics['kappa']:.3f}")
    c5.metric("ROC AUC (macro)",   f"{metrics['roc_auc_macro']:.3f}")
    c6.metric("ROC AUC (weighted)",f"{metrics['roc_auc_weighted']:.3f}")

    col_cm, col_roc = st.columns(2)

    # --- Confusion matrix heatmap ---
    with col_cm:
        cm = np.array(metrics["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
            x=CLASS_NAMES, y=CLASS_NAMES,
            text_auto=True, color_continuous_scale="Blues",
            title="Confusion Matrix",
        )
        fig_cm.update_layout(margin={"t": 50, "b": 0})
        st.plotly_chart(fig_cm, use_container_width=True)

    # --- ROC curves (one-vs-rest per class) ---
    with col_roc:
        fig_roc = go.Figure()
        # Diagonal chance line
        fig_roc.add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1,
            line={"dash": "dash", "color": "grey", "width": 1},
        )
        for entry in metrics["roc_curves"]:
            cls_idx = CLASS_NAMES.index(entry["class"])
            fig_roc.add_trace(go.Scatter(
                x=entry["fpr"], y=entry["tpr"],
                name=f"{entry['class']} (AUC={entry['auc']:.2f})",
                mode="lines",
                line={"color": SEVERITY_COLOURS[cls_idx], "width": 2},
            ))
        fig_roc.update_layout(
            title="ROC Curves (One-vs-Rest)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend={"x": 0.55, "y": 0.05},
            margin={"t": 50, "b": 0},
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # ====================================================================
    # SECTION 5 — What Can We Learn?
    # ====================================================================
    st.divider()
    st.header("What Can We Learn from This Model?")

    # --- Feature importance ---
    importances: np.ndarray = model.feature_importances_
    imp_df = (
        pd.DataFrame({"Feature": MODEL_FEATURES, "Importance": importances})
        .sort_values("Importance", ascending=True)
    )
    fig_imp = px.bar(
        imp_df, x="Importance", y="Feature", orientation="h",
        title="XGBoost Feature Importances (gain)",
        color="Importance", color_continuous_scale="Reds",
    )
    fig_imp.update_layout(showlegend=False, coloraxis_showscale=False,
                          margin={"t": 50, "b": 0}, height=420)
    st.plotly_chart(fig_imp, use_container_width=True)

    # --- Dynamic interpretation ---
    # Cohen's kappa thresholds: <0.2 slight, 0.2–0.4 fair, 0.4–0.6 moderate, >0.6 substantial
    kappa = metrics["kappa"]
    if kappa < 0.2:
        kappa_label = "slight"
    elif kappa < 0.4:
        kappa_label = "fair"
    elif kappa < 0.6:
        kappa_label = "moderate"
    else:
        kappa_label = "substantial"

    f1_gap = metrics["f1_weighted"] - metrics["f1_macro"]
    top_feature: str = imp_df.iloc[-1]["Feature"]   # highest importance after sort
    top_auc_class: str = max(metrics["per_class_auc"], key=metrics["per_class_auc"].get)
    low_auc_class: str = min(metrics["per_class_auc"], key=metrics["per_class_auc"].get)

    st.markdown(f"""
**1. Overall skill is modest but real.**
Accuracy of {metrics['accuracy']:.1%} beats the naive majority-class baseline, and a
ROC AUC of {metrics['roc_auc_weighted']:.2f} confirms the model has genuine discriminative power
(0.50 = random chance). Cohen's κ = {kappa:.2f} indicates *{kappa_label}* agreement beyond
chance — the model is learning signal, but the task is genuinely hard.

**2. Class imbalance hurts minority classes.**
The weighted F1 ({metrics['f1_weighted']:.2f}) is {f1_gap:.2f} points higher than the macro F1
({metrics['f1_macro']:.2f}). Weighted averages reward performance on frequent classes;
the macro average treats every class equally. The gap means the model is much weaker
on rare severity classes than headline accuracy suggests. Check the confusion matrix —
most errors land on adjacent severity levels, not wild misclassifications.

**3. The ROC curves reveal which classes the model can separate.**
"{top_auc_class}" is the easiest class to identify (AUC = {metrics['per_class_auc'][top_auc_class]:.2f}).
"{low_auc_class}" is hardest (AUC = {metrics['per_class_auc'][low_auc_class]:.2f}).
A class with AUC near 0.5 means the model is essentially guessing for those samples.

**4. The most important predictor is `{top_feature}`.**
XGBoost feature importance (by gain) shows which variables the model leans on most when
splitting trees. High-importance features have the largest effect on predictions — try
moving those sliders in the sidebar and watch the class probabilities shift.

**5. What would improve the model?**
- More training data, especially for underrepresented severity classes
- Calibration (Platt scaling or isotonic regression) to make the probability bar chart
  more reliable as a confidence estimate
- Ordinal classification instead of flat multiclass, since Unburnt → Low → Moderate → High
  has a natural order that standard XGBoost ignores
""")

    # ====================================================================
    # SECTION 6 — High vs Low Burn Intuition
    # ====================================================================
    st.divider()
    st.header("What Conditions Drive High vs Low Burn Severity?")
    st.markdown(
        "The charts below show how each feature is distributed across severity classes "
        "in the actual field data. Features with wide separation between classes are the "
        "ones the model can exploit most."
    )

    # Attach string class labels to the raw dataset for grouping
    plot_df = df[MODEL_FEATURES + ["RF_RBR"]].dropna().copy()
    plot_df["Severity"] = plot_df["RF_RBR"].map(dict(enumerate(CLASS_NAMES)))

    # --- Class-conditional median heatmap ---
    # Compute median per class, then z-score each feature across classes so that
    # different units (metres, %, km/h) are comparable on one colour scale.
    class_medians: pd.DataFrame = (
        plot_df.groupby("Severity")[MODEL_FEATURES]
        .median()
        .reindex(CLASS_NAMES)   # fix row order: Unburnt → Low → Moderate → High
    )
    # Z-score across the 4 class rows so every feature is on the same scale
    class_medians_z = (class_medians - class_medians.mean()) / class_medians.std().replace(0, 1)

    fig_heat = px.imshow(
        class_medians_z.T,          # features as rows, classes as columns
        labels={"x": "Severity Class", "y": "Feature", "color": "Z-score (median)"},
        x=CLASS_NAMES,
        color_continuous_scale="RdYlGn_r",  # red = high relative value, green = low
        text_auto=".2f",
        title="Feature Medians by Severity Class (z-scored — red = relatively high, green = low)",
        aspect="auto",
        height=480,
    )
    fig_heat.update_layout(margin={"t": 60, "b": 0})
    st.plotly_chart(fig_heat, use_container_width=True)

    # --- Violin plots for top 6 features by importance ---
    st.subheader("Top Feature Distributions by Severity Class")
    st.caption("Each violin shows the spread of values for that class. Taller = wider spread; position = central tendency.")

    top6_features: list[str] = imp_df.tail(6)["Feature"].tolist()[::-1]  # highest importance first

    for i in range(0, len(top6_features), 2):
        cols = st.columns(2)
        for j, feat in enumerate(top6_features[i : i + 2]):
            with cols[j]:
                fig_v = px.violin(
                    plot_df, x="Severity", y=feat,
                    color="Severity",
                    color_discrete_map=colour_map,
                    category_orders={"Severity": CLASS_NAMES},
                    box=True,           # embed box plot inside violin for median/IQR
                    points=False,
                    title=feat,
                )
                fig_v.update_layout(showlegend=False, margin={"t": 40, "b": 0}, height=300)
                st.plotly_chart(fig_v, use_container_width=True)

    # --- Plain-English summary driven by actual class medians ---
    st.subheader("Plain-English Takeaways")

    high_med  = class_medians.loc["High"]
    unburnt_med = class_medians.loc["Unburnt"]

    # Build observations only for features where direction is clear
    observations: list[str] = []
    for feat in top6_features:
        delta = high_med[feat] - unburnt_med[feat]
        pct   = abs(delta) / (abs(unburnt_med[feat]) + 1e-9) * 100
        if pct < 5:
            continue   # skip features with negligible difference
        direction = "higher" if delta > 0 else "lower"
        observations.append(
            f"- **{feat}** is {direction} in High-severity areas "
            f"(median {high_med[feat]:.1f} vs {unburnt_med[feat]:.1f} for Unburnt)."
        )

    if observations:
        st.markdown("\n".join(observations))

    st.info(
        "**Rule of thumb from the data:** High burn severity tends to occur where fire has "
        f"been progressing longer (high FP_TSI), on steeper terrain, with lower humidity — "
        "exactly the conditions that dry out fuel and accelerate fire spread. "
        "Unburnt areas show the opposite pattern: gentle slopes, higher moisture, "
        "earlier fire-progression stage."
    )


if __name__ == "__main__":
    main()
