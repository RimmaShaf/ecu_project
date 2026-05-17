"""
ML engine: stratified Random Forest analysis by burn severity class.
Reproduces the R script approach — separate models per burn class,
RMSE via k-fold CV, feature importance per class and feature subset.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error
from typing import Any

from src.data_pipeline import load_and_audit_data

# ── Feature subsets (matching R script groupings) ────────────────────────────
ENV_FEATURES: list[str] = ["TPI", "TWI", "Slope", "Asp_C", "Elev", "YSLB"]
MET_FEATURES: list[str] = ["WS", "WSA", "WDC", "WDAC", "KBDI", "AT", "DPT", "RH", "WBT", "SDI"]
ALL_FEATURES: list[str] = ENV_FEATURES + MET_FEATURES

TARGET: str = "RBR_F1"
CLASS_COL: str = "RF_RBR"
CLASS_LABELS: dict[int, str] = {0: "Unburnt", 1: "Low", 2: "Medium", 3: "High"}

MODEL_PATH = "models/bushfire_model.joblib"
SCHEMA_PATH = "models/feature_schema.json"
RESULTS_PATH = "models/analysis_results.json"

RF_PARAMS: dict[str, Any] = {
    "n_estimators": 2000,
    "max_nodes": 15,
    "min_samples_leaf": 14,
    "random_state": 42,
}


def _build_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=RF_PARAMS["n_estimators"],
        max_leaf_nodes=RF_PARAMS["max_nodes"],
        min_samples_leaf=RF_PARAMS["min_samples_leaf"],
        random_state=RF_PARAMS["random_state"],
        n_jobs=-1,
    )


def _cv_rmse(model: RandomForestRegressor, X: pd.DataFrame, y: pd.Series, folds: int) -> float:
    """Return mean RMSE across k-fold CV."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)
    neg_mse = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_squared_error")
    return float(np.sqrt(-neg_mse.mean()))


def _feature_importance(model: RandomForestRegressor, features: list[str]) -> dict[str, float]:
    return {f: round(float(imp), 6) for f, imp in zip(features, model.feature_importances_)}


def _train_subset(
    df: pd.DataFrame, features: list[str], label: str, folds: int
) -> dict[str, Any]:
    """Train one RF on df[features] → TARGET; return RMSE and importances."""
    X = df[features]
    y = df[TARGET]
    model = _build_rf()
    rmse = _cv_rmse(model, X, y, folds)
    model.fit(X, y)  # refit on full subset after CV
    importances = _feature_importance(model, features)
    # sort descending for readability
    importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))
    print(f"  [{label}]  RMSE={rmse:.4f}  top feature={next(iter(importances))}")
    return {"rmse": round(rmse, 6), "feature_importance": importances}


def run_stratified_analysis(data_filepath: str) -> dict[str, Any]:
    """
    Core reanalysis — mirrors the R script structure:
      - Full dataset (all / env / met features)
      - Per burn-severity class (all / env / met features)
    Results saved to models/analysis_results.json.
    """
    df, audit = load_and_audit_data(data_filepath)
    print(f"Audit: {audit}\n")

    results: dict[str, Any] = {"audit": audit, "classes": {}, "full_dataset": {}}

    # ── Full dataset ─────────────────────────────────────────────────────────
    print("=== Full dataset ===")
    for subset_name, features in [("all", ALL_FEATURES), ("env", ENV_FEATURES), ("met", MET_FEATURES)]:
        results["full_dataset"][subset_name] = _train_subset(df, features, f"full/{subset_name}", folds=10)

    # ── Per burn-severity class ───────────────────────────────────────────────
    for class_id, class_name in CLASS_LABELS.items():
        subset_df = df[df[CLASS_COL] == class_id].copy()
        n = len(subset_df)
        # Use 5-fold for small classes to avoid empty test folds
        folds = 5 if n < 150 else 10
        print(f"\n=== {class_name} (n={n}, {folds}-fold CV) ===")
        results["classes"][class_name] = {"n": n}
        for subset_name, features in [("all", ALL_FEATURES), ("env", ENV_FEATURES), ("met", MET_FEATURES)]:
            results["classes"][class_name][subset_name] = _train_subset(
                subset_df, features, f"{class_name}/{subset_name}", folds=folds
            )

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {RESULTS_PATH}")
    return results


def train_and_export_model(data_filepath: str) -> None:
    """Train the app inference model on all features; save joblib + schema."""
    df, _ = load_and_audit_data(data_filepath)

    with open(SCHEMA_PATH, "w") as f:
        json.dump(ALL_FEATURES, f)

    X = df[ALL_FEATURES]
    y = df[TARGET]
    model = _build_rf()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")
    print(f"Schema saved → {SCHEMA_PATH}")


if __name__ == "__main__":
    run_stratified_analysis("data/WF_Data_V3.csv")
    train_and_export_model("data/WF_Data_V3.csv")
