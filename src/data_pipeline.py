import os
import pandas as pd


# Columns that must be present in the raw CSV
_REQUIRED_COLS: list[str] = ["RF_RBR", "Elev", "SDI"]


def load_and_audit_data(filepath: str) -> tuple[pd.DataFrame, dict]:
    """Load WF_Data_V3.csv, drop rows missing the burn-severity target, and
    return both the clean DataFrame and a quality-audit dictionary."""

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Pass the path to WF_Data_V3.csv relative to your working directory."
        )

    df_raw: pd.DataFrame = pd.read_csv(filepath)

    missing_cols = [c for c in _REQUIRED_COLS if c not in df_raw.columns]
    if missing_cols:
        raise KeyError(
            f"Expected columns not found in dataset: {missing_cols}. "
            f"Available columns: {list(df_raw.columns)}"
        )

    total_rows: int = len(df_raw)

    # Drop rows where the burn-severity target is null — we cannot train on them
    df_clean: pd.DataFrame = df_raw.dropna(subset=["RF_RBR"]).copy()

    rows_dropped: int = total_rows - len(df_clean)
    pct_dropped: float = round((rows_dropped / total_rows) * 100, 4) if total_rows else 0.0

    audit: dict = {
        "total_rows_loaded": total_rows,
        "rows_dropped_missing_target": rows_dropped,
        "pct_nulls_dropped": pct_dropped,
        "clean_sample_size": len(df_clean),
        "elevation_mean": round(float(df_clean["Elev"].mean()), 4),
        "elevation_median": round(float(df_clean["Elev"].median()), 4),
        "sdi_mean": round(float(df_clean["SDI"].mean()), 4),
        "sdi_median": round(float(df_clean["SDI"].median()), 4),
    }

    return df_clean, audit
