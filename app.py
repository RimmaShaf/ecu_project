"""
Minimal Streamlit app for Playwright visual testing (Task 5).
Accepts a single slider input and displays a dummy prediction metric.
"""
import streamlit as st

st.set_page_config(page_title="ECU Bushfire Severity", layout="wide")

st.title("ECU Bushfire Severity Predictor")
st.markdown("Adjust the slider below to simulate a prediction input.")

elevation = st.slider(
    label="Elevation (m)",
    min_value=0,
    max_value=1000,
    value=300,
    step=10,
)

# Simple linear stand-in so the metric updates visibly with slider movement
predicted_severity: float = round(elevation * 0.042 + 1.5, 2)

st.metric(
    label="Predicted Fire Severity Index",
    value=predicted_severity,
    delta=round(predicted_severity - 14.1, 2),
)

st.caption("Model: RandomForestRegressor (placeholder output for visual testing)")
