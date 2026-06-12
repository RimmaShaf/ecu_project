"""Data ingestion pipeline for the Wooroloo bushfire severity dataset (ECU Dataset 140).

Loads the raw CSV of 1,000 field-sampled points from the February 2021
Wooroloo bushfire (WA) and prepares a typed feature matrix / target vector
for the machine-learning engine.
"""

from pathlib import Path

import pandas as pd

# Resolve paths relative to the repository root so the pipeline works
# regardless of the caller's current working directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = PROJECT_ROOT / "data" / "WF_Data_V3.csv"

# Continuous target: RBR_F1 is the Relativized Burn Ratio (satellite-derived
# burn severity). Higher values mean more severe burning.
TARGET: str = "RBR_F1"

# Model features, mirroring the feature set used in the original R analysis.
# Soil and Veg_Com are excluded because they are integer-coded categories
# with low interaction effects (see data/RF Regression WF Factors.R).
FEATURES: list[str] = [
    # --- Topographic / fuel ---
    "TPI",    # Topographic Position Index (ridge vs. valley)
    "TWI",    # Topographic Wetness Index
    "Slope",  # Slope in degrees
    "Asp_C",  # Cosine-transformed aspect (northness)
    "Elev",   # Elevation (m)
    "YSLB",   # Years Since Last Burn (fuel age)
    # --- Drought / fuel dryness ---
    "KBDI",   # Keetch-Byram Drought Index
    "SDI",    # Soil Dryness Index
    # --- Weather at time of burn ---
    "WS",     # Wind speed
    "WSA",    # Wind speed aloft
    "WDC",    # Wind direction (cosine-transformed)
    "WDAC",   # Wind direction aloft (cosine-transformed)
    "AT",     # Air temperature (deg C)
    "DPT",    # Dew point temperature (deg C)
    "RH",     # Relative humidity (%)
    "WBT",    # Wet bulb temperature (deg C)
]

# Extra columns kept for visualisation in the Streamlit app (not model inputs).
DISPLAY_COLUMNS: list[str] = ["POINT_X", "POINT_Y", "Location", "RF_RBRcat"]

# Severity classes in increasing order of damage, used for ordered plotting.
SEVERITY_ORDER: list[str] = ["Unburnt", "Low", "Moderate", "High"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the bushfire dataset.

    Returns only the columns the project needs (features, target, display
    columns) so downstream code never depends on unused raw columns.
    """
    df: pd.DataFrame = pd.read_csv(path)

    # Fail fast if the CSV schema drifts from what the model expects.
    required: list[str] = FEATURES + [TARGET] + DISPLAY_COLUMNS
    missing: list[str] = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset at {path} is missing columns: {missing}")

    df = df[required].copy()

    # The model cannot handle missing values, so drop incomplete rows
    # (the shipped dataset has none; this guards future data revisions).
    df = df.dropna(subset=FEATURES + [TARGET])

    # Enforce numeric dtypes on every model column so a stray string in a
    # future CSV revision surfaces here, not inside scikit-learn.
    df[FEATURES + [TARGET]] = df[FEATURES + [TARGET]].astype("float64")

    return df.reset_index(drop=True)


def get_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a loaded dataframe into the feature matrix X and target y.

    Column order of X is fixed by FEATURES — the exact order the model is
    trained with and therefore the order app.py must use for predictions.
    """
    X: pd.DataFrame = df[FEATURES]
    y: pd.Series = df[TARGET]
    return X, y


if __name__ == "__main__":
    data = load_data()
    X, y = get_features_and_target(data)
    print(f"Loaded {len(data)} rows | {X.shape[1]} features | target '{TARGET}'")
    print(f"Severity mix:\n{data['RF_RBRcat'].value_counts().to_string()}")
