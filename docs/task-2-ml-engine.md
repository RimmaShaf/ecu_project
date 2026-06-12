# Task 2: Production ML Engine & Feature Schema

**File:** `src/ml_engine.py`  
**Branch:** `feat/ml-engine`  
**Depends on:** Task 1 (`load_and_audit_data` must be working)

---

## Why This Matters

The most common silent failure in student ML projects is a mismatch between training features and inference features. A model trained on `['Elevation', 'SDI', 'Slope']` will silently produce garbage if the app later passes `['Slope', 'Elevation', 'SDI']`. This task introduces **feature schema serialization** — saving the exact feature list to a JSON file so the frontend can validate against it at runtime rather than crash without explanation.

---

## Deliverables

- [x] `train_and_export_model()` function implemented with full type hints
- [x] `models/bushfire_model.joblib` saved after training
- [x] `models/feature_schema.json` saved with the exact ordered feature list
- [x] R² and MAE printed to stdout during training
- [x] R², MAE, hyperparameters, and feature list logged to **trackio**
- [x] Script runnable as `python src/ml_engine.py` from the project root

---

## Feature List

Confirm exact column names against `WF_Data_V3.csv`, but the target features are:

```python
FEATURES: list[str] = [
    "Elevation",
    "SDI",
    "Aspect",
    "Slope",
    "Temp",
    "WindSpeed",
]
TARGET: str = "burn_severity"   # confirm actual column name from dataset
```

> This list is the source of truth. It must be written to `models/feature_schema.json` **before** training begins — not after — to enforce that the schema drives the training, not the other way around.

---

## Function Signature

```python
def train_and_export_model(data_filepath: str) -> None:
    ...
```

---

## Implementation Steps

1. **Import** `load_and_audit_data` from `src.data_pipeline`. Print the audit dict so training runs are self-documenting.
2. **Define** `FEATURES` and `TARGET` as module-level constants.
3. **Export the schema first:** write `FEATURES` to `models/feature_schema.json` using `json.dump`.
4. **Start a trackio run:** `trackio.init(project="bushfire-severity", config={...})` — log hyperparameters and the feature list as run config.
5. **Build** `X = df[FEATURES]` and `y = df[TARGET]`.
6. **Split** into train/test sets (`test_size=0.2`, `random_state=42`). Include a comment explaining why we split — to evaluate the model on data it has never seen.
7. **Train** a `RandomForestRegressor(n_estimators=100, random_state=42)`.
8. **Evaluate:** print `R²` (`r2_score`) and `MAE` (`mean_absolute_error`) on the test set, and `trackio.log({"r2": ..., "mae": ...})`.
9. **Save** the trained model to `models/bushfire_model.joblib` using `joblib.dump`.
10. **Finish the run** with `trackio.finish()` so the dashboard closes the experiment cleanly.

## Experiment Tracking (trackio)

We use [trackio](https://github.com/gradio-app/trackio) — a lightweight, local-first
experiment tracker with a Weights & Biases-compatible API. Why trackio over MLflow:

- No server to run — data is stored locally under `./trackio/` by default.
- `wandb`-compatible: `trackio.init / log / finish` mirror the W&B SDK.
- Built-in Gradio dashboard: `trackio show` opens a UI to compare runs.

Minimal usage inside `train_and_export_model`:

```python
import trackio

run = trackio.init(
    project="bushfire-severity",
    name="rf-baseline",
    config={
        "model": "RandomForestRegressor",
        "n_estimators": 100,
        "random_state": 42,
        "features": FEATURES,
        "target": TARGET,
        "test_size": 0.2,
    },
)

# ... after evaluation ...
trackio.log({"r2": r2, "mae": mae})
trackio.finish()
```

To inspect runs:

```bash
trackio show
```

---

## `models/feature_schema.json` Format

```json
["Elevation", "SDI", "Aspect", "Slope", "Temp", "WindSpeed"]
```

A plain JSON array. Simple, version-controllable, human-readable.

---

## How to Run

```bash
source .venv/bin/activate
python src/ml_engine.py
```

Expected output (values will vary):

```
Audit: {'total_rows_loaded': 1200, 'clean_sample_size': 1187, ...}
R²:  0.81
MAE: 0.34
Model saved → models/bushfire_model.joblib
Schema saved → models/feature_schema.json
```

---

## Acceptance Criteria

- [x] Both `models/bushfire_model.joblib` and `models/feature_schema.json` exist after running the script.
- [x] `feature_schema.json` is a valid JSON array with the exact feature strings used in training.
- [x] R² and MAE are printed (any reasonable values — just verifying the metrics pipeline works).
- [x] The script is idempotent — running it twice overwrites cleanly without error.
- [x] A trackio run appears under project `bushfire-severity` with logged `r2`, `mae`, and the feature/hyperparameter config.

---

## Commit Message

```
feat(ml): train random forest and export joblib model with feature schema
```
