# Task 1: Data Ingestion & Auditing Pipeline

**File:** `src/data_pipeline.py`  
**Branch:** `feat/data-pipeline`  
**Depends on:** Task 0 (environment must be active)

---

## Why This Matters

Data ingestion is not a silent one-pass script. Every real production pipeline generates an **audit trail** — metadata that proves the data entering the model is trustworthy and quantifies what was discarded. This task teaches students that data cleaning is a form of quality control reporting, not just row deletion.

---

## Deliverables

- [ ] `load_and_audit_data()` function implemented with full type hints
- [ ] Null/invalid rows dropped with counts recorded
- [ ] Audit dictionary returned alongside the clean DataFrame
- [ ] Function importable from `src/data_pipeline.py` without side effects

---

## Function Signature

```python
def load_and_audit_data(filepath: str) -> tuple[pd.DataFrame, dict]:
    ...
```

### Returns

| Key | Type | Description |
|-----|------|-------------|
| `df` | `pd.DataFrame` | Cleaned dataset, ready for ML |
| `audit` | `dict` | Metadata about the cleaning process |

### Audit Dictionary Structure

```python
{
    "total_rows_loaded": int,
    "rows_dropped_missing_target": int,
    "pct_nulls_dropped": float,
    "clean_sample_size": int,
    "elevation_mean": float,
    "elevation_median": float,
    "sdi_mean": float,
    "sdi_median": float,
}
```

---

## Implementation Steps

1. **Load** the CSV at `filepath` into a `pd.DataFrame`.
2. **Record** `total_rows_loaded` before any cleaning.
3. **Identify the target column** — the burn severity variable (confirm column name from `WF_Data_V3.csv`).
4. **Drop rows** where the target column is null. Record how many were dropped.
5. **Compute audit statistics** on `Elevation` and `SDI` (or equivalent columns in the dataset).
6. **Return** the clean DataFrame and the audit dict as a tuple.

> **Constraint:** This function must have no Streamlit imports. It is pure Python/Pandas and must work in isolation (e.g., called from `ml_engine.py` or a test script).

---

## Defensive Programming Notes

- Use `.copy()` after filtering to avoid `SettingWithCopyWarning` downstream.
- Validate that `filepath` exists before attempting to load; raise a clear `FileNotFoundError` with a helpful message if not.
- Check that expected columns are present after loading; raise `KeyError` with column names if any are missing.

---

## How to Verify

```bash
cd wooroloo-app
source .venv/bin/activate
python -c "
from src.data_pipeline import load_and_audit_data
df, audit = load_and_audit_data('data/WF_Data_V3.csv')
print(df.shape)
print(audit)
"
```

Expected: a DataFrame shape printed, and an audit dict with numeric values (no `None` or `NaN` entries).

---

## Acceptance Criteria

- [ ] Function returns a tuple of `(pd.DataFrame, dict)` — not just a DataFrame.
- [ ] Audit dict contains all 8 keys listed above.
- [ ] Rows with a null burn severity target are dropped, not filled.
- [ ] No Streamlit-specific code in this file.

---

## Commit Message

```
feat(data): implement clean data ingestion pipeline with audit trail
```
