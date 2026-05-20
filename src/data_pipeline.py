import os
import pandas as pd

# Columns that must be present for the pipeline to proceed
REQUIRED_COLUMNS: list[str] = ["RF_RBR", "Elev", "SDI"]

# The burn severity target — RF_RBR is the Relativized Burn Ratio used for regression
TARGET_COLUMN: str = "RF_RBR"


def load_and_audit_data(filepath: str) -> tuple[pd.DataFrame, dict]:
    """Load the Wooroloo bushfire CSV and return a clean DataFrame with an audit trail."""

    # Guard: confirm the file actually exists before pandas tries to open it
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Run the app from the project root and pass 'data/WF_Data_V3.csv'."
        )

    raw_df: pd.DataFrame = pd.read_csv(filepath)

    # Baseline count before any cleaning
    total_rows_loaded: int = len(raw_df)

    # Guard: verify all expected columns are present
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise KeyError(
            f"Expected columns are missing from the dataset: {missing_cols}. "
            f"Found columns: {raw_df.columns.tolist()}"
        )

    # Drop rows where the target is null — we cannot train or evaluate without a label
    rows_with_target: pd.DataFrame = raw_df.dropna(subset=[TARGET_COLUMN])
    rows_dropped_missing_target: int = total_rows_loaded - len(rows_with_target)

    # .copy() prevents SettingWithCopyWarning when downstream code modifies the frame
    clean_df: pd.DataFrame = rows_with_target.copy()

    clean_sample_size: int = len(clean_df)

    # Percentage of rows discarded — useful for detecting data quality regressions
    pct_nulls_dropped: float = round(
        (rows_dropped_missing_target / total_rows_loaded) * 100, 4
    )

    audit: dict = {
        "total_rows_loaded": total_rows_loaded,
        "rows_dropped_missing_target": rows_dropped_missing_target,
        "pct_nulls_dropped": pct_nulls_dropped,
        "clean_sample_size": clean_sample_size,
        "elevation_mean": round(float(clean_df["Elev"].mean()), 4),
        "elevation_median": round(float(clean_df["Elev"].median()), 4),
        "sdi_mean": round(float(clean_df["SDI"].mean()), 4),
        "sdi_median": round(float(clean_df["SDI"].median()), 4),
    }

    return clean_df, audit
