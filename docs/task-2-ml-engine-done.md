# Task 2: Production ML Engine & Feature Schema

**File:** `src/ml_engine.py`  
**Branch:** `feat/ml-engine`  
**Depends on:** Task 1 (`load_and_audit_data` must be working)

---

## Why This Matters

The most common silent failure in student ML projects is a mismatch between training features and inference features. A model trained on `['Elevation', 'SDI', 'Slope']` will silently produce garbage if the app later passes `['Slope', 'Elevation', 'SDI']`. This task introduces **feature schema serialization** — saving the exact feature list to a JSON file so the frontend can validate against it at runtime rather than crash without explanation.

---

## Deliverables

- [ ] `train_and_export_model()` function implemented with full type hints
- [ ] `models/bushfire_model.joblib` saved after training
- [ ] `models/feature_schema.json` saved with the exact ordered feature list
- [ ] R² and MAE printed to stdout during training
- [ ] Script runnable as `python src/ml_engine.py` from the project root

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
4. **Build** `X = df[FEATURES]` and `y = df[TARGET]`.
5. **Split** into train/test sets (`test_size=0.2`, `random_state=42`). Include a comment explaining why we split — to evaluate the model on data it has never seen.
6. **Train** a `RandomForestRegressor(n_estimators=100, random_state=42)`.
7. **Evaluate:** print `R²` (`r2_score`) and `MAE` (`mean_absolute_error`) on the test set.
8. **Save** the trained model to `models/bushfire_model.joblib` using `joblib.dump`.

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

- [ ] Both `models/bushfire_model.joblib` and `models/feature_schema.json` exist after running the script.
- [ ] `feature_schema.json` is a valid JSON array with the exact feature strings used in training.
- [ ] R² and MAE are printed (any reasonable values — just verifying the metrics pipeline works).
- [ ] The script is idempotent — running it twice overwrites cleanly without error.

---

## Commit Message

```
feat(ml): train random forest and export joblib model with feature schema
```
