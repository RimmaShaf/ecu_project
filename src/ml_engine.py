"""
ml_engine.py — classification engine for bushfire burn severity.

Predicts the 4-class Relativized Burn Ratio (RF_RBR):
  0 = Unburnt  |  1 = Low  |  2 = Moderate  |  3 = High

Models searched: RandomForestClassifier, XGBClassifier.
Primary metric  : weighted F1 (handles class imbalance, used for optuna + promotion).
Also logged     : accuracy, Cohen's kappa (appropriate for ordinal classes).

Feature set is expanded beyond the original 6 columns — the prior engine was
running *regressors* on integer class labels and optimising R², which is
meaningless for a classification target.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable

_PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Must be set before trackio is imported.
os.environ.setdefault("TRACKIO_DIR", os.path.join(_PROJECT_ROOT, "trackio"))

import joblib
import numpy as np
import pandas as pd
import trackio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import cross_val_score, train_test_split

from src.data_pipeline import load_and_audit_data
from src import ml_tracking

# --------------------------------------------------------------------------- #
# Feature contract
# --------------------------------------------------------------------------- #
# Expanded beyond the original 6 columns. Keys are friendly/schema names;
# values are the CSV column names. RBR_F1 and RF_RBRcat are excluded (leakage).
FEATURE_MAPPING: dict[str, str] = {
    "Slope":        "Slope",     # gradient — strongest individual predictor
    "FP_TSI":       "FP_TSI",    # fire-progression time-since-ignition
    "TWI":          "TWI",       # topographic wetness index
    "DewPoint":     "DPT",       # dew-point temperature
    "WindSpeed":    "WS",        # instantaneous wind speed
    "WindSpeedAvg": "WSA",       # average wind speed
    "FireProg":     "Fire_Prog", # fire progression stage
    "KBDI":         "KBDI",      # Keetch-Byram Drought Index
    "Humidity":     "RH",        # relative humidity
    "Elevation":    "Elev",      # elevation (metres)
    "TPI":          "TPI",       # topographic position index
    "YSLB":         "YSLB",      # years since last burn (fuel load proxy)
    "VegCom":       "Veg_Com",   # vegetation community (integer-encoded)
    "Soil":         "Soil",      # soil type (integer-encoded)
    "Aspect":       "Asp",       # aspect
    "SDI":          "SDI",       # structure/density index
}

SCHEMA_FEATURES: list[str] = list(FEATURE_MAPPING.keys())
FEATURES: list[str] = list(FEATURE_MAPPING.values())
TARGET: str = "RF_RBR"
CLASS_NAMES: list[str] = ["Unburnt", "Low", "Moderate", "High"]

MODEL_PATH: str    = "models/bushfire_model.joblib"
SCHEMA_PATH: str   = "models/feature_schema.json"
REPORT_PATH: str   = "models/training_report.json"

RANDOM_STATE: int       = 42
TEST_SIZE: float        = 0.2
SEARCH_BUDGET: int      = 40        # trials per family
TIME_BUDGET_MINUTES: int = 30
CV_FOLDS: int           = 5
SCORING: str            = "f1_weighted"   # primary metric
PROMOTION_MARGIN: float = 0.01            # challenger must beat champion by 1 pp
CHAMPION_FAMILY: str    = "random_forest"

TRACKIO_PROJECT: str = "bushfire-severity"
SWEEP_NAME: str      = "sweep-clf-rf-xgb-v1"

# XGBoost — optional native lib
try:
    from xgboost import XGBClassifier  # noqa: F401
    _XGB_AVAILABLE: bool = True
    _XGB_IMPORT_ERROR: str = ""
except Exception as exc:
    _XGB_AVAILABLE = False
    _XGB_IMPORT_ERROR = str(exc)


# --------------------------------------------------------------------------- #
# Optuna search-space builders
# --------------------------------------------------------------------------- #
def _build_random_forest(trial: "optuna.Trial") -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        # balanced_subsample reweights each bootstrap to counter class imbalance
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _build_xgboost(trial: "optuna.Trial") -> Any:
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        # use_label_encoder removed in XGB 1.6+; eval_metric avoids the warning
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


BUILDERS: dict[str, Callable[["optuna.Trial"], Any]] = {
    "random_forest": _build_random_forest,
}
if _XGB_AVAILABLE:
    BUILDERS["xgboost"] = _build_xgboost


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _read_prior_champion_f1() -> float | None:
    """Read the previous run's champion weighted-F1 from training_report.json."""
    if not os.path.exists(REPORT_PATH):
        return None
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as fh:
            prior = json.load(fh)
        val = prior.get("champion_test_f1_weighted")
        return float(val) if val is not None else None
    except Exception:
        return None


def _select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    clean = df.dropna(subset=FEATURES).copy()
    return clean, before - len(clean)


def _instantiate_best(family: str, params: dict[str, Any]) -> Any:
    if family == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
    if family == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
            **params,
        )
    raise ValueError(f"Unknown family: {family}")


def _clf_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute the three classification metrics we care about."""
    return {
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro":    float(f1_score(y_true, y_pred, average="macro",    zero_division=0)),
        "accuracy":    float(accuracy_score(y_true, y_pred)),
        "kappa":       float(cohen_kappa_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# Family search
# --------------------------------------------------------------------------- #
def _run_family_search(
    family: str,
    builder: Callable[["optuna.Trial"], Any],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int,
    deadline: float,
    seed: int,
    step_counter: list[int],
) -> dict[str, Any]:
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: "optuna.Trial") -> float:
        if time.time() > deadline:
            raise optuna.TrialPruned("time budget exhausted")
        estimator = builder(trial)
        scores = cross_val_score(
            estimator, x_train, y_train, cv=CV_FOLDS, scoring=SCORING, n_jobs=-1
        )
        mean_cv = float(np.mean(scores))
        trackio.log({f"trial_cv_{SCORING}__{family}": mean_cv}, step=step_counter[0])
        step_counter[0] += 1
        return mean_cv

    for _ in range(n_trials):
        if time.time() > deadline:
            break
        try:
            study.optimize(objective, n_trials=1, catch=())
        except optuna.TrialPruned:
            break
        except Exception as exc:
            trackio.log({f"trial_failed__{family}": 1.0}, step=step_counter[0])
            step_counter[0] += 1
            print(f"    trial failed in {family}: {str(exc)[:120]}")

    completed = [t for t in study.trials if t.value is not None]
    if not completed:
        return {
            "family": family,
            "best_params": {},
            f"best_cv_{SCORING}": None,
            "n_trials": len(study.trials),
            "status": "no_successful_trials",
        }
    return {
        "family": family,
        "best_params": dict(study.best_params),
        f"best_cv_{SCORING}": float(study.best_value),
        "n_trials": len(completed),
        "status": "ok",
    }


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def train_and_export_model(data_filepath: str) -> None:
    seed = ml_tracking.set_seeds(RANDOM_STATE)

    clean_df, audit = load_and_audit_data(data_filepath)
    print("=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))

    _write_json(SCHEMA_PATH, SCHEMA_FEATURES)
    print(f"\nWrote feature schema -> {SCHEMA_PATH}")

    model_df, rows_dropped = _select_features(clean_df)
    x: pd.DataFrame = model_df[FEATURES].copy()
    y: pd.Series    = model_df[TARGET].copy()
    print(f"Rows dropped (null features): {rows_dropped}")
    print(f"Training matrix: X={x.shape}, y={y.shape}")
    print(f"Class distribution:\n{y.value_counts().sort_index().rename(index=dict(enumerate(CLASS_NAMES)))}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True, stratify=y
    )

    split_fingerprint: dict[str, Any] = {
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "train_index_hash": int(pd.util.hash_pandas_object(x_train.index).sum()),
        "test_index_hash":  int(pd.util.hash_pandas_object(x_test.index).sum()),
    }

    skipped: dict[str, str] = {}
    if not _XGB_AVAILABLE:
        skipped["xgboost"] = f"import failed: {_XGB_IMPORT_ERROR[:200]}"
    families = list(BUILDERS.keys())
    print(f"\nFamilies: {families}")
    if skipped:
        print(f"Skipped : {skipped}")

    n_families = len(families)
    per_family_trials = max(10, SEARCH_BUDGET // n_families)
    deadline = time.time() + TIME_BUDGET_MINUTES * 60

    family_results: list[dict[str, Any]] = []
    step_counter: list[int] = [0]

    with ml_tracking.track_run(
        run_name=SWEEP_NAME,
        project=TRACKIO_PROJECT,
        params={
            "phase": "sweep",
            "task": "classification",
            "n_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
            "primary_metric": SCORING,
            "features": SCHEMA_FEATURES,
            "csv_features": FEATURES,
            "target": TARGET,
            "test_size": TEST_SIZE,
            "stratified_split": True,
            "search_strategy": "optuna",
            "budget": SEARCH_BUDGET,
            "per_family_trials": per_family_trials,
            "cv_folds": CV_FOLDS,
            "promotion_margin": PROMOTION_MARGIN,
            "champion_family": CHAMPION_FAMILY,
            "candidate_families": families,
            "skipped_families": skipped,
            "feature_mapping": FEATURE_MAPPING,
            "split_fingerprint": split_fingerprint,
        },
        seed=seed,
    ):
        # --- Search phase ---
        for family in families:
            print(f"\n--- searching {family} ({per_family_trials} trials) ---")
            result = _run_family_search(
                family=family,
                builder=BUILDERS[family],
                x_train=x_train,
                y_train=y_train,
                n_trials=per_family_trials,
                deadline=deadline,
                seed=seed,
                step_counter=step_counter,
            )
            family_results.append(result)
            print(f"    best cv_{SCORING}={result.get(f'best_cv_{SCORING}')}")

        # --- Refit + test-set evaluation ---
        candidate_reports: list[dict[str, Any]] = []
        fitted: dict[str, Any] = {}

        for result in family_results:
            family = result["family"]
            if result["status"] != "ok":
                candidate_reports.append({"family": family, "status": result["status"]})
                continue

            model = _instantiate_best(family, result["best_params"])
            model.fit(x_train, y_train)
            preds = model.predict(x_test)
            metrics = _clf_metrics(y_test, preds)
            fitted[family] = model

            print(f"\n  {family} test metrics: {metrics}")
            print(classification_report(y_test, preds, target_names=CLASS_NAMES))

            candidate_reports.append({
                "family":          family,
                "status":          "ok",
                f"cv_{SCORING}":   result[f"best_cv_{SCORING}"],
                "test_f1_weighted": metrics["f1_weighted"],
                "test_f1_macro":    metrics["f1_macro"],
                "test_accuracy":    metrics["accuracy"],
                "test_kappa":       metrics["kappa"],
                "best_params":      result["best_params"],
            })

        # --- Champion selection ---
        scored = {c["family"]: c for c in candidate_reports if c.get("status") == "ok"}
        if CHAMPION_FAMILY not in scored:
            raise RuntimeError(f"Champion family '{CHAMPION_FAMILY}' failed; cannot proceed.")

        champion_f1 = scored[CHAMPION_FAMILY]["test_f1_weighted"]
        best_challenger: str | None = None
        best_challenger_f1 = champion_f1

        for family, report in scored.items():
            if family == CHAMPION_FAMILY:
                continue
            if report["test_f1_weighted"] > best_challenger_f1:
                best_challenger_f1 = report["test_f1_weighted"]
                best_challenger = family

        promoted_family = CHAMPION_FAMILY
        if best_challenger and best_challenger_f1 - champion_f1 > PROMOTION_MARGIN:
            promoted_family = best_challenger
            promotion_reason = (
                f"{best_challenger} beat {CHAMPION_FAMILY} on test f1_weighted by "
                f"{best_challenger_f1 - champion_f1:.4f} > margin {PROMOTION_MARGIN}"
            )
        else:
            promotion_reason = (
                f"no challenger beat '{CHAMPION_FAMILY}' "
                f"(test f1_weighted={champion_f1:.4f}) by margin {PROMOTION_MARGIN}"
            )

        winner = scored[promoted_family]
        final_model = fitted[promoted_family]
        final_metrics = {
            "f1_weighted": winner["test_f1_weighted"],
            "f1_macro":    winner["test_f1_macro"],
            "accuracy":    winner["test_accuracy"],
            "kappa":       winner["test_kappa"],
        }

        # Compare against incumbent
        incumbent_f1 = _read_prior_champion_f1()
        promote_over_incumbent = (
            incumbent_f1 is None or final_metrics["f1_weighted"] > incumbent_f1 + PROMOTION_MARGIN
        )

        print("\n=== CHAMPION TEST METRICS ===")
        print(f"Promoted family : {promoted_family}")
        print(f"Reason          : {promotion_reason}")
        for k, v in final_metrics.items():
            print(f"  {k:20s}: {v:.4f}")

        # Export model
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(final_model, MODEL_PATH)
        print(f"\nSaved champion -> {MODEL_PATH}")

        # Per-slice metrics by elevation tercile
        elev_terciles = pd.qcut(
            x_test["Elev"], q=3,
            labels=["low_elev", "mid_elev", "high_elev"],
            duplicates="drop",
        )
        final_preds = final_model.predict(x_test)
        slice_metrics: dict[str, dict[str, float]] = {}
        for band in elev_terciles.cat.categories:
            mask = (elev_terciles == band).to_numpy()
            if mask.sum() >= 5:
                band_metrics = _clf_metrics(y_test[mask], final_preds[mask])
                slice_metrics[str(band)] = band_metrics

        ml_tracking.log_metrics_with_slices(
            overall={
                "test_f1_weighted": final_metrics["f1_weighted"],
                "test_f1_macro":    final_metrics["f1_macro"],
                "test_accuracy":    final_metrics["accuracy"],
                "test_kappa":       final_metrics["kappa"],
                # keep legacy keys so the dashboard doesn't break
                "f1_weighted":      final_metrics["f1_weighted"],
                "accuracy":         final_metrics["accuracy"],
                "kappa":            final_metrics["kappa"],
            },
            slices=slice_metrics,
        )

        ml_tracking.log_model(
            model=final_model,
            artifact_path="champion_model",
            input_example=x_test.head(5),
        )

        # Training report
        report_payload: dict[str, Any] = {
            "winner":                       promoted_family,
            "champion_family":              CHAMPION_FAMILY,
            "task":                         "classification",
            "n_classes":                    len(CLASS_NAMES),
            "class_names":                  CLASS_NAMES,
            "primary_metric":               SCORING,
            "promotion_margin":             PROMOTION_MARGIN,
            "promotion_decision":           promotion_reason,
            "incumbent_champion_test_f1":   incumbent_f1,
            "promoted_over_incumbent":      promote_over_incumbent,
            "champion_test_f1_weighted":    final_metrics["f1_weighted"],
            "champion_test_f1_macro":       final_metrics["f1_macro"],
            "champion_test_accuracy":       final_metrics["accuracy"],
            "champion_test_kappa":          final_metrics["kappa"],
            "candidates":                   candidate_reports,
            "feature_mapping_spec_to_csv":  FEATURE_MAPPING,
            "schema_feature_order":         SCHEMA_FEATURES,
            "csv_feature_order":            FEATURES,
            "target_csv_column":            TARGET,
            "rows_dropped_null_features":   rows_dropped,
            "data_audit":                   audit,
            "split_fingerprint":            split_fingerprint,
            "skipped_families":             skipped,
            "search_config": {
                "strategy":            "optuna",
                "budget":              SEARCH_BUDGET,
                "per_family_trials":   per_family_trials,
                "time_budget_minutes": TIME_BUDGET_MINUTES,
                "cv_folds":            CV_FOLDS,
                "scoring":             SCORING,
            },
        }
        _write_json(REPORT_PATH, report_payload)
        ml_tracking.log_artifacts([SCHEMA_PATH, REPORT_PATH, MODEL_PATH])
        print(f"Wrote training report -> {REPORT_PATH}")

    print("\nDone.")


if __name__ == "__main__":
    train_and_export_model("data/WF_Data_V3.csv")
