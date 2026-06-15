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
- Plotly Express `scatter_mapbox` of historical data points, color-coded by burn severity class:
  ```python
  # Coordinate columns in the dataset are POINT_X (longitude) and POINT_Y (latitude)
  # The burn class label column is RF_RBRcat (Unburnt / Low / Moderate / High)
  px.scatter_mapbox(
      df, lat="POINT_Y", lon="POINT_X",
      color="RF_RBRcat",
      color_discrete_map={"Unburnt": "green", "Low": "yellow", "Moderate": "orange", "High": "red"},
      mapbox_style="open-street-map",
  )
  ```

---

## Section 2: The Simulation (Sidebar)

**Purpose:** Allow the user to construct a hypothetical fire environment.

The trained model uses **16 features** split into two logical groups — environmental (terrain) and meteorological. Organise the sidebar into two `st.sidebar.expander` blocks to keep it scannable.

### Environmental inputs (`st.sidebar.expander("🏔️ Terrain & Fuel")`)

All bounds derived from actual dataset min/max:

| Feature | Widget | Min | Max | Step | Notes |
|---------|--------|-----|-----|------|-------|
| `Elev` — Elevation (m) | `st.slider` | 10 | 325 | 1 | |
| `Slope` — Slope (°) | `st.slider` | 0 | 25 | 0.5 | |
| `Asp_C` — Aspect cosine | `st.slider` | -1.0 | 1.0 | 0.05 | cos(aspect); -1=S, 0=E/W, +1=N |
| `TPI` — Topo Position Index | `st.slider` | -60 | 46 | 1 | |
| `TWI` — Topographic Wetness | `st.slider` | -8.0 | 11.0 | 0.5 | |
| `YSLB` — Years since last burn | `st.slider` | 2 | 65 | 1 | |

### Meteorological inputs (`st.sidebar.expander("🌡️ Weather at Ignition")`)

| Feature | Widget | Min | Max | Step | Notes |
|---------|--------|-----|-----|------|-------|
| `AT` — Air Temp (°C) | `st.slider` | 24.0 | 36.0 | 0.5 | |
| `RH` — Relative Humidity (%) | `st.slider` | 11 | 40 | 1 | |
| `DPT` — Dew Point Temp (°C) | `st.slider` | 0.0 | 18.0 | 0.5 | |
| `WBT` — Wet Bulb Temp (°C) | `st.slider` | 14.0 | 24.0 | 0.5 | |
| `WS` — Wind Speed (km/h) | `st.slider` | 8 | 31 | 1 | |
| `WSA` — Wind Speed Avg (km/h) | `st.slider` | 9 | 29 | 1 | |
| `WDC` — Wind Direction cosine | `st.slider` | -1.0 | 1.0 | 0.05 | |
| `WDAC` — Wind Dir Avg cosine | `st.slider` | -1.0 | 1.0 | 0.05 | |
| `KBDI` — Keetch-Byram Index | `st.slider` | 157 | 165 | 1 | fire danger index |
| `SDI` — Severity/Drought Index | `st.slider` | 184 | 193 | 1 | |

**Input validation:**
- If `RH < 0` or `RH > 100` → `st.sidebar.error("RH must be 0–100%.")` and `st.stop()`
- If `Elev < 0` → `st.sidebar.error("Elevation cannot be negative.")` and `st.stop()`

---

## Section 3: The Prediction

**Purpose:** Run inference and communicate risk clearly.

```python
# Load schema to guarantee correct feature order — order matters for the RF
schema: list[str] = load_schema()

user_inputs: dict[str, float] = {
    "TPI": tpi, "TWI": twi, "Slope": slope, "Asp_C": asp_c,
    "Elev": elev, "YSLB": yslb,
    "WS": ws, "WSA": wsa, "WDC": wdc, "WDAC": wdac,
    "KBDI": kbdi, "AT": at, "DPT": dpt,
    "RH": rh, "WBT": wbt, "SDI": sdi,
}

# Assemble vector in schema order — never hardcode the order in app.py
feature_vector = np.array([[user_inputs[feat] for feat in schema]])

model = load_model()
prediction: float = model.predict(feature_vector)[0]
```

**Output display:**
- `st.metric("Predicted RBR (burn severity)", f"{prediction:.3f}")`
- Dynamic risk label based on data-driven quantile boundaries (Q1=0.24, Q3=0.48):

| Predicted RBR | Risk Label | Description |
|---------------|------------|-------------|
| < 0.24 | Low / Unburnt | Conditions unlikely to support severe fire spread |
| 0.24 – 0.48 | Moderate | Monitor conditions; fire possible under wind changes |
| > 0.48 | High | Severe fire behaviour likely; extreme caution advised |

> **Why these thresholds?** They are the 25th and 75th percentiles of `RBR_F1` in the training data, not arbitrary round numbers. Using data-derived cutoffs avoids misleading the user when near-zero RBR is common in the Unburnt stratum.

---

## Acceptance Criteria

- [ ] Adjusting a sidebar slider updates the prediction without a full page reload error.
- [ ] The Plotly map renders on load using `POINT_X`/`POINT_Y` coordinates and `RF_RBRcat` colour.
- [ ] Invalid input (e.g. negative elevation) shows an error and halts execution cleanly via `st.stop()`.
- [ ] The feature vector assembly uses `feature_schema.json` order — not a hardcoded list in `app.py`.
- [ ] No model training code exists anywhere in `app.py`.
- [ ] Both sidebar expanders are present and labelled (Terrain & Fuel / Weather at Ignition).

---

## Commit Messages

```
feat(ui): add narrative section with historical scatter-mapbox
feat(ui): add sidebar simulation controls with input validation
feat(ui): wire schema-ordered prediction output with dynamic risk labels
```
