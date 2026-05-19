# Tasks 3 & 4: Structured UX App

**File:** `app.py`  
**Branch:** `feat/streamlit-ui`  
**Depends on:** Tasks 1 & 2 (model and schema files must exist in `models/`)

---

## Why This Matters

The app is the product. A working model hidden behind a poor interface fails to communicate its value. This task teaches students to think in three layers — **context** (why does this matter?), **simulation** (what-if inputs), and **output** (what does the model say?) — which mirrors real-world dashboard design. The feature schema integration shows defensive programming in a live UI context.

---

## Deliverables

- [ ] App loads model and schema without re-training
- [ ] Three clearly separated UI sections (narrative, simulation, prediction)
- [ ] Input validation prevents impossible values
- [ ] Feature vector is assembled in schema-guaranteed order
- [ ] Plotly map of historical data renders correctly
- [ ] App runs without errors: `streamlit run app.py`

---

## Performance Rules

Wrap all heavy loading in Streamlit caching decorators. These run once and cache results for the app's lifetime:

```python
@st.cache_resource
def load_model() -> RandomForestRegressor:
    return joblib.load("models/bushfire_model.joblib")

@st.cache_data
def load_schema() -> list[str]:
    with open("models/feature_schema.json") as f:
        return json.load(f)

@st.cache_data
def load_data() -> pd.DataFrame:
    df, _ = load_and_audit_data("data/WF_Data_V3.csv")
    return df
```

> **Rule:** Never call `joblib.load()` or `pd.read_csv()` outside a cached function. Every Streamlit rerun (triggered by slider interaction) re-executes the script — uncached loads would retrain or reload on every user interaction.

---

## Section 1: The Narrative

**Purpose:** Ground the user in the real-world context before they interact with the simulation.

**Contents:**
- App title: `🌲 Wooroloo Bushfire Severity Predictor`
- Brief paragraph about the 2021 Wooroloo fire (cause, affected area, severity)
- Plotly Express `scatter_mapbox` of historical data points, color-coded by actual burn severity
  - Use `px.scatter_mapbox(df, lat="Lat", lon="Lon", color="burn_severity", ...)`
  - Set `mapbox_style="open-street-map"` (no API key required)

---

## Section 2: The Simulation (Sidebar)

**Purpose:** Allow the user to construct a hypothetical fire environment.

**Controls to build:**

| Input | Widget | Constraints |
|-------|--------|-------------|
| Elevation (m) | `st.slider` | 0 – 1200 |
| SDI | `st.number_input` | min=0.0, step=0.1 |
| Aspect (°) | `st.slider` | 0 – 360 |
| Slope (°) | `st.slider` | 0 – 90 |
| Temperature (°C) | `st.slider` | -5 – 50 |
| Wind Speed (km/h) | `st.number_input` | min=0.0, max=200.0 |

**Input validation:**
- If SDI < 0 → `st.sidebar.error("SDI cannot be negative.")` and `st.stop()`
- If Wind Speed > 200 → `st.sidebar.error("Wind speed exceeds plausible range.")` and `st.stop()`

---

## Section 3: The Prediction

**Purpose:** Run inference and communicate risk clearly.

**Implementation:**

```python
# Load schema to guarantee correct feature order
schema: list[str] = load_schema()

# Build input dict from sidebar values
user_inputs: dict[str, float] = {
    "Elevation": elevation,
    "SDI": sdi,
    "Aspect": aspect,
    "Slope": slope,
    "Temp": temperature,
    "WindSpeed": wind_speed,
}

# Assemble vector in schema order — this is the defensive step
feature_vector = np.array([[user_inputs[feat] for feat in schema]])

# Predict
model = load_model()
prediction: float = model.predict(feature_vector)[0]
```

**Output display:**
- `st.metric("Predicted Burn Severity", f"{prediction:.2f}")`
- Dynamic risk description text block based on prediction range:

| Predicted Value | Risk Label | Description |
|----------------|------------|-------------|
| < 0.3 | Low Risk | Conditions unlikely to support severe fire spread |
| 0.3 – 0.6 | Moderate Risk | Monitor conditions; fire possible under wind changes |
| > 0.6 | High Risk | Severe fire behaviour likely; extreme caution advised |

---

## Acceptance Criteria

- [ ] Adjusting a sidebar slider updates the prediction without a full page reload error.
- [ ] The Plotly map renders on load.
- [ ] Invalid input (negative SDI) shows an error and halts execution cleanly via `st.stop()`.
- [ ] The feature vector assembly uses `feature_schema.json` order — not a hardcoded list in `app.py`.
- [ ] No model training code exists anywhere in `app.py`.

---

## Commit Messages

```
feat(ui): add narrative section with historical scatter-mapbox
feat(ui): add sidebar simulation controls with input validation
feat(ui): wire schema-ordered prediction output with dynamic risk labels
```
