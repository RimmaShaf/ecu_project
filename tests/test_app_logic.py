"""
Unit tests for app.py logic — feature vector order, model output range,
risk label classification, and data loading.

Run with: .venv/bin/python -m pytest tests/test_app_logic.py -v
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest

# Ensure the project root is on sys.path so src imports resolve
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import load_and_audit_data

# ---------------------------------------------------------------------------
# Helpers — mirrors app.py logic, kept standalone so tests have no Streamlit dep
# ---------------------------------------------------------------------------

SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_schema.json"
MODEL_PATH = PROJECT_ROOT / "models" / "bushfire_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "WF_Data_V3.csv"


def _load_schema() -> list[str]:
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def _default_user_inputs(
    slope: float = 10.0,
    aspect: float = 180.0,
    elevation: float = 300.0,
    temperature: float = 30.0,
    wind_speed: float = 20.0,
    sdi: float = 50.0,
) -> dict[str, Any]:
    """Mirror the user_inputs dict from app.py with configurable sidebar values."""
    return {
        "TPI": 0.0,
        "TWI": 0.0,
        "Slope": float(slope),
        "Asp_C": float(aspect),
        "Elev": float(elevation),
        "YSLB": 0.0,
        "WS": wind_speed,
        "WSA": wind_speed,
        "WDC": 0.0,
        "WDAC": 0.0,
        "KBDI": 0.0,
        "AT": temperature,
        "DPT": 0.0,
        "RH": 0.0,
        "WBT": 0.0,
        "SDI": sdi,
    }


def _classify_risk(prediction: float) -> str:
    """Standalone copy of the risk label logic from app.py — kept in sync manually."""
    if prediction < 0.3:
        return "Low Risk"
    elif prediction <= 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"


# ---------------------------------------------------------------------------
# Test 1 — Feature vector shape and key coverage
# ---------------------------------------------------------------------------

class TestFeatureVectorOrder:

    def test_shape_is_1_by_n_features(self) -> None:
        """Feature vector must be (1, n_features) to match model training shape."""
        schema = _load_schema()
        user_inputs = _default_user_inputs()
        feature_vector = np.array([[user_inputs[feat] for feat in schema]])
        assert feature_vector.shape == (1, len(schema)), (
            f"Expected shape (1, {len(schema)}), got {feature_vector.shape}"
        )

    def test_no_keyerror_on_schema_lookup(self) -> None:
        """Every key in the schema must exist in user_inputs — no missing features."""
        schema = _load_schema()
        user_inputs = _default_user_inputs()
        # This should not raise a KeyError
        _ = [user_inputs[feat] for feat in schema]

    def test_schema_length_matches_expected(self) -> None:
        """Schema should contain exactly 16 features as defined during training."""
        schema = _load_schema()
        assert len(schema) == 16, f"Expected 16 features, got {len(schema)}"

    def test_schema_order_matches_app_py(self) -> None:
        """Verify the first and last feature names match the expected training order."""
        schema = _load_schema()
        assert schema[0] == "TPI", f"Expected first feature 'TPI', got '{schema[0]}'"
        assert schema[-1] == "SDI", f"Expected last feature 'SDI', got '{schema[-1]}'"


# ---------------------------------------------------------------------------
# Test 2 — Model output range
# ---------------------------------------------------------------------------

class TestModelOutputRange:

    def test_prediction_is_finite_float(self) -> None:
        """Model.predict() must return a finite float (not NaN or inf)."""
        schema = _load_schema()
        user_inputs = _default_user_inputs()
        feature_vector = np.array([[user_inputs[feat] for feat in schema]])
        model = joblib.load(MODEL_PATH)
        result = float(model.predict(feature_vector)[0])

        assert not math.isnan(result), "Prediction is NaN — model or inputs are corrupt"
        assert not math.isinf(result), "Prediction is infinite — unexpected model output"

    def test_prediction_is_float_type(self) -> None:
        """Result of model.predict() coerced to float must be a Python float."""
        schema = _load_schema()
        user_inputs = _default_user_inputs()
        feature_vector = np.array([[user_inputs[feat] for feat in schema]])
        model = joblib.load(MODEL_PATH)
        result = float(model.predict(feature_vector)[0])

        assert isinstance(result, float), f"Expected float, got {type(result)}"

    def test_prediction_within_plausible_rbr_range(self) -> None:
        """RBR values should be within a plausible range for burned terrain."""
        schema = _load_schema()
        user_inputs = _default_user_inputs()
        feature_vector = np.array([[user_inputs[feat] for feat in schema]])
        model = joblib.load(MODEL_PATH)
        result = float(model.predict(feature_vector)[0])

        # RBR is typically in the range -1 to 1 for remote-sensing burn indices
        assert -2.0 <= result <= 2.0, (
            f"Prediction {result:.4f} is outside the expected RBR range [-2, 2]"
        )


# ---------------------------------------------------------------------------
# Test 3 — Risk label boundary values
# ---------------------------------------------------------------------------

class TestRiskLabelLogic:

    @pytest.mark.parametrize("value,expected", [
        (0.1,  "Low Risk"),        # well below lower threshold
        (0.3,  "Moderate Risk"),   # exactly at boundary — app.py uses < 0.3 for Low Risk
        (0.5,  "Moderate Risk"),   # mid-range moderate
        (0.6,  "Moderate Risk"),   # exactly at upper boundary — app.py uses <= 0.6
        (0.8,  "High Risk"),       # above upper threshold
    ])
    def test_boundary_values(self, value: float, expected: str) -> None:
        """Risk label must match expected string at each boundary value."""
        result = _classify_risk(value)
        assert result == expected, (
            f"Input {value}: expected '{expected}', got '{result}'"
        )

    def test_negative_value_is_low_risk(self) -> None:
        """Negative predictions (unburned) should be classified as Low Risk."""
        assert _classify_risk(-0.5) == "Low Risk"

    def test_exactly_zero_is_low_risk(self) -> None:
        assert _classify_risk(0.0) == "Low Risk"

    def test_high_end_is_high_risk(self) -> None:
        assert _classify_risk(1.0) == "High Risk"


# ---------------------------------------------------------------------------
# Test 4 — Data loading
# ---------------------------------------------------------------------------

class TestDataLoading:

    def test_required_columns_present(self) -> None:
        """Loaded DataFrame must contain POINT_X, POINT_Y, and RF_RBR."""
        df, _ = load_and_audit_data(str(DATA_PATH))
        for col in ("POINT_X", "POINT_Y", "RF_RBR"):
            assert col in df.columns, f"Required column '{col}' missing from DataFrame"

    def test_dataframe_is_not_empty(self) -> None:
        """Clean DataFrame must have at least one row."""
        df, _ = load_and_audit_data(str(DATA_PATH))
        assert len(df) > 0, "Loaded DataFrame is empty"

    def test_audit_dict_keys(self) -> None:
        """Audit dict must contain expected summary keys."""
        _, audit = load_and_audit_data(str(DATA_PATH))
        expected_keys = {
            "total_rows_loaded",
            "rows_dropped_missing_target",
            "pct_nulls_dropped",
            "clean_sample_size",
        }
        for key in expected_keys:
            assert key in audit, f"Audit dict missing key '{key}'"

    def test_no_null_target(self) -> None:
        """After cleaning, RF_RBR column must have zero null values."""
        df, _ = load_and_audit_data(str(DATA_PATH))
        null_count = df["RF_RBR"].isna().sum()
        assert null_count == 0, f"Found {null_count} null values in RF_RBR after cleaning"
