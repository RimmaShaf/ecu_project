"""
ml_engine.py — production ML training engine for bushfire burn severity.

Trains a regression model to predict the Relativized Burn Ratio (RF_RBR) from
six environmental/meteorological features. The champion is Random Forest; we
also search Gradient Boosting / XGBoost / LightGBM and promote a challenger
only if it beats the champion on the primary metric (R^2) by a fixed margin.

Key correctness concern (from the task spec): the spec's *friendly* feature
names DO NOT match the CSV columns. We train on the real CSV columns but write
the friendly names into models/feature_schema.json, keeping a single ordered
mapping so schema order, training order, and future inference order all agree.

Every trial (including failures) is logged to trackio via src.ml_tracking so the
run metadata is complete and the experiment is reproducible.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable

# Allow `python src/ml_engine.py` from the project root: ensure the project root
# (parent of src/) is importable so the `src.` package imports resolve.
_PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Pin the trackio run store to ./trackio inside the repo (per the spec's
# `storage_dir`). trackio reads TRACKIO_DIR at import time, so this MUST be set
# before `import trackio` / `from src import ml_tracking` runs below.
os.environ.setdefault("TRACKIO_DIR", os.path.join(_PROJECT_ROOT, "trackio"))

import joblib
import numpy as np
import pandas as pd
import trackio
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.data_pipeline import load_and_audit_data
from src import ml_tracking

# --------------------------------------------------------------------------- #
# Feature contract
# --------------------------------------------------------------------------- #
# FEATURE_MAPPING is the single source of truth for feature ORDER. The keys are
# the spec's friendly names (what the frontend validates against) and the values
# are the actual CSV columns we train on. Python dicts preserve insertion order,
# so we derive both lists from this one mapping to guarantee they never drift.
FEATURE_MAPPING: dict[str, str] = {
    "Elevation": "Elev",
    "SDI": "SDI",
    "Aspect": "Asp",
    "Slope": "Slope",
    "Temp": "AT",        # AT = air temperature
    "WindSpeed": "WS",
}

# Friendly names — written to feature_schema.json and used by the app.
SCHEMA_FEATURES: list[str] = list(FEATURE_MAPPING.keys())
# Real CSV columns — what we actually train on, in the same order.
FEATURES: list[str] = list(FEATURE_MAPPING.values())
# Regression target: the Relativized Burn Ratio.
TARGET: str = "RF_RBR"

# Output artifact paths (relative to project root).
MODEL_PATH: str = "models/bushfire_model.joblib"
SCHEMA_PATH: str = "models/feature_schema.json"
REPORT_PATH: str = "models/training_report.json"

# Reproducibility + split config (from the spec).
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# Search config (from the spec's `search` block).
SEARCH_BUDGET: int = 60
TIME_BUDGET_MINUTES: int = 30
PER_FAMILY_MIN_TRIALS: int = 8
CV_FOLDS: int = 5
SCORING: str = "r2"
PROMOTION_MARGIN: float = 0.005
CHAMPION_FAMILY: str = "random_forest"
# Spec default_params for the random_forest champion; logged as run config so a
# trackio run always records the headline hyperparameter even when the search
# selects a tuned value.
DEFAULT_RF_N_ESTIMATORS: int = 100

# trackio project + run names. The project groups all runs in the local store.
TRACKIO_PROJECT: str = "bushfire-severity"
SWEEP_NAME: str = "sweep-task-2-ml-engine"

# Optional model families — imported defensively so a missing native library
# (e.g. libomp for xgboost/lightgbm) degrades to "skipped" instead of crashing.
try:
    from xgboost import XGBRegressor  # noqa: F401

    _XGB_AVAILABLE: bool = True
    _XGB_IMPORT_ERROR: str = ""
except Exception as exc:  # pragma: no cover - environment dependent
    _XGB_AVAILABLE = False
    _XGB_IMPORT_ERROR = str(exc)

try:
    from lightgbm import LGBMRegressor  # noqa: F401

    _LGBM_AVAILABLE: bool = True
    _LGBM_IMPORT_ERROR: str = ""
except Exception as exc:  # pragma: no cover - environment dependent
    _LGBM_AVAILABLE = False
    _LGBM_IMPORT_ERROR = str(exc)


# --------------------------------------------------------------------------- #
# Per-family optuna search-space + estimator builders
# --------------------------------------------------------------------------- #
def _build_random_forest(trial: "optuna.Trial") -> RandomForestRegressor:
    """Sample a RandomForest config from the trial's search space."""
    return RandomForestRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 1.0]),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _build_gradient_boosting(trial: "optuna.Trial") -> GradientBoostingRegressor:
    """Sample a GradientBoosting config from the trial's search space."""
    return GradientBoostingRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 6),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        random_state=RANDOM_STATE,
    )


def _build_xgboost(trial: "optuna.Trial") -> Any:
    """Sample an XGBoost config from the trial's search space."""
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


def _build_lightgbm(trial: "optuna.Trial") -> Any:
    """Sample a LightGBM config from the trial's search space."""
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", -1, 12),
        num_leaves=trial.suggest_int("num_leaves", 15, 127),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


# Registry of available families -> their estimator builder. We populate this
# dynamically so unavailable native libs are simply absent (and reported).
BUILDERS: dict[str, Callable[["optuna.Trial"], Any]] = {
    "random_forest": _build_random_forest,
    "gradient_boosting": _build_gradient_boosting,
}
if _XGB_AVAILABLE:
    BUILDERS["xgboost"] = _build_xgboost
if _LGBM_AVAILABLE:
    BUILDERS["lightgbm"] = _build_lightgbm


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write_json(path: str, payload: Any) -> None:
    """Write a JSON file, creating parent dirs. Idempotent (overwrites)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _read_prior_champion_r2() -> float | None:
    """Read the previous run's champion test r2 from training_report.json.

    This is the trackio-world replacement for an mlflow model-registry alias:
    instead of comparing against a 'champion' alias's tagged metric, we compare
    the new champion against the metric persisted by the last run. Returns None
    when there is no prior report (first run) or it is unreadable.
    """
    if not os.path.exists(REPORT_PATH):
        return None
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as handle:
            prior = json.load(handle)
        value = prior.get("champion_test_r2")
        return float(value) if value is not None else None
    except Exception:
        return None


def _select_and_prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows with nulls in any selected feature column.

    The loader already dropped null-target rows. Here we additionally guard the
    feature matrix so the estimators don't choke on NaNs. Returns the cleaned
    frame and the number of rows dropped for the audit report.
    """
    before: int = len(df)
    clean: pd.DataFrame = df.dropna(subset=FEATURES).copy()
    dropped: int = before - len(clean)
    return clean, dropped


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
    """Run one optuna study for a single model family.

    trackio (unlike mlflow) has no first-class nested-run concept, so instead of
    opening a child run per trial we log each trial's CV score into the single
    open sweep run via ``trackio.log(..., step=...)``. ``step_counter`` is a
    one-element list used as a shared, monotonically increasing step across all
    families so every trial gets a distinct point on the dashboard. Returns the
    best params + CV score for the family.
    """
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: "optuna.Trial") -> float:
        # Enforce the wall-clock time budget shared across all families.
        if time.time() > deadline:
            raise optuna.TrialPruned("time budget exhausted")

        estimator = builder(trial)
        # k-fold CV on the TRAINING set only — test data is never touched here.
        scores = cross_val_score(
            estimator, x_train, y_train, cv=CV_FOLDS, scoring=SCORING, n_jobs=-1
        )
        mean_cv: float = float(np.mean(scores))

        # Log this trial's CV score into the open sweep run. The metric key is
        # namespaced by family so families stay distinguishable on the chart.
        trackio.log(
            {f"trial_cv_{SCORING}__{family}": mean_cv},
            step=step_counter[0],
        )
        step_counter[0] += 1

        return mean_cv

    # Drive optuna one trial at a time so we can honor the wall-clock budget and
    # continue past any single failed trial.
    for _ in range(n_trials):
        if time.time() > deadline:
            break
        try:
            study.optimize(objective, n_trials=1, catch=())
        except optuna.TrialPruned:
            break
        except Exception as exc:  # record the failure, then continue the search
            trackio.log(
                {f"trial_failed__{family}": 1.0},
                step=step_counter[0],
            )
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


def _instantiate_best(family: str, params: dict[str, Any]) -> Any:
    """Build a concrete estimator for `family` from already-chosen params.

    Mirrors the builders but takes fixed params (no trial). Used to refit the
    winning config on the full training set.
    """
    if family == "random_forest":
        return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if family == "gradient_boosting":
        return GradientBoostingRegressor(random_state=RANDOM_STATE, **params)
    if family == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **params)
    if family == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params)
    raise ValueError(f"Unknown family: {family}")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def train_and_export_model(data_filepath: str) -> None:
    """Load data, search models, select a champion, and export artifacts.

    Steps follow the spec's implementation_steps exactly. All artifacts are
    overwritten on each run (idempotent).
    """
    seed: int = ml_tracking.set_seeds(RANDOM_STATE)

    # --- Step 1: load via the audited loader and print the audit dict -------- #
    clean_df, audit = load_and_audit_data(data_filepath)
    print("=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))

    # --- Step 3 (early): write the friendly schema BEFORE training ----------- #
    # Writing first means a downstream consumer always has a schema even if
    # training later fails. Order matches FEATURE_MAPPING / training order.
    _write_json(SCHEMA_PATH, SCHEMA_FEATURES)
    print(f"\nWrote feature schema -> {SCHEMA_PATH}: {SCHEMA_FEATURES}")

    # --- Step 4: build X/y, dropping null-feature rows ----------------------- #
    model_df, rows_dropped_features = _select_and_prepare_features(clean_df)
    x: pd.DataFrame = model_df[FEATURES].copy()
    y: pd.Series = model_df[TARGET].copy()
    print(f"Rows dropped for null features: {rows_dropped_features}")
    print(f"Training matrix: X={x.shape}, y={y.shape}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )

    # Split fingerprint — lets us prove the same split was used across runs.
    split_fingerprint: dict[str, Any] = {
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_index_hash": int(pd.util.hash_pandas_object(x_train.index).sum()),
        "test_index_hash": int(pd.util.hash_pandas_object(x_test.index).sum()),
    }

    # Report which families are runnable vs skipped (and why).
    skipped: dict[str, str] = {}
    if not _XGB_AVAILABLE:
        skipped["xgboost"] = f"import failed: {_XGB_IMPORT_ERROR[:200]}"
    if not _LGBM_AVAILABLE:
        skipped["lightgbm"] = f"import failed: {_LGBM_IMPORT_ERROR[:200]}"
    families: list[str] = list(BUILDERS.keys())
    print(f"\nSearchable families: {families}")
    if skipped:
        print(f"Skipped families: {skipped}")

    # Allocate trials across families: equal share, at least the per-family min.
    n_families: int = len(families)
    per_family_trials: int = max(PER_FAMILY_MIN_TRIALS, SEARCH_BUDGET // n_families)
    deadline: float = time.time() + TIME_BUDGET_MINUTES * 60

    # --- Step 5: run the optuna search under one trackio sweep run ----------- #
    # trackio has no nested-run concept, so all sweep metadata that mlflow would
    # have stored as run tags is folded into the run `config` here (model,
    # hyperparameter search settings, the split fingerprint, the feature
    # mapping, and which families were skipped). The spec's required config
    # fields (model, n_estimators/hyperparams, features, target, test_size) are
    # included so a single trackio run fully documents the experiment.
    family_results: list[dict[str, Any]] = []
    # Shared, monotonically increasing step across every family's trials.
    step_counter: list[int] = [0]

    with ml_tracking.track_run(
        run_name=SWEEP_NAME,
        project=TRACKIO_PROJECT,
        params={
            "phase": "sweep",
            "model": CHAMPION_FAMILY,
            "n_estimators": DEFAULT_RF_N_ESTIMATORS,
            "random_state": RANDOM_STATE,
            "features": SCHEMA_FEATURES,
            "csv_features": FEATURES,
            "target": TARGET,
            "test_size": TEST_SIZE,
            "search_strategy": "optuna",
            "budget": SEARCH_BUDGET,
            "per_family_min_trials": PER_FAMILY_MIN_TRIALS,
            "cv_folds": CV_FOLDS,
            "scoring": SCORING,
            "promotion_margin": PROMOTION_MARGIN,
            "champion_family": CHAMPION_FAMILY,
            "per_family_trials": per_family_trials,
            "candidate_families": families,
            "skipped_families": skipped,
            "feature_mapping": FEATURE_MAPPING,
            "split_fingerprint": split_fingerprint,
        },
        seed=seed,
    ):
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

        # --- Step 6: refit each family's best config on the full training set, #
        # then score ONCE on the held-out test set.                            #
        candidate_reports: list[dict[str, Any]] = []
        fitted: dict[str, Any] = {}
        for result in family_results:
            family = result["family"]
            if result["status"] != "ok":
                candidate_reports.append(
                    {
                        "family": family,
                        "status": result["status"],
                        f"cv_{SCORING}": None,
                        "test_r2": None,
                        "test_mae": None,
                        "best_params": result["best_params"],
                    }
                )
                continue

            model = _instantiate_best(family, result["best_params"])
            model.fit(x_train, y_train)
            preds = model.predict(x_test)
            test_r2: float = float(r2_score(y_test, preds))
            test_mae: float = float(mean_absolute_error(y_test, preds))
            fitted[family] = model

            candidate_reports.append(
                {
                    "family": family,
                    "status": "ok",
                    f"cv_{SCORING}": result[f"best_cv_{SCORING}"],
                    "test_r2": test_r2,
                    "test_mae": test_mae,
                    "best_params": result["best_params"],
                }
            )

        # --- Step 7: selection + promotion decision -------------------------- #
        # Champion = random_forest. A challenger is only promoted if it beats
        # the champion's TEST r2 by more than PROMOTION_MARGIN.
        scored = {c["family"]: c for c in candidate_reports if c["status"] == "ok"}
        if CHAMPION_FAMILY not in scored:
            raise RuntimeError(
                f"Champion family '{CHAMPION_FAMILY}' produced no scored model; "
                "cannot proceed."
            )

        champion_r2: float = scored[CHAMPION_FAMILY]["test_r2"]
        best_challenger: str | None = None
        best_challenger_r2: float = champion_r2
        for family, report in scored.items():
            if family == CHAMPION_FAMILY:
                continue
            if report["test_r2"] > best_challenger_r2:
                best_challenger_r2 = report["test_r2"]
                best_challenger = family

        promoted_family: str = CHAMPION_FAMILY
        promotion_reason: str
        if (
            best_challenger is not None
            and best_challenger_r2 - champion_r2 > PROMOTION_MARGIN
        ):
            promoted_family = best_challenger
            promotion_reason = (
                f"{best_challenger} beat champion {CHAMPION_FAMILY} on test r2 by "
                f"{best_challenger_r2 - champion_r2:.4f} > margin {PROMOTION_MARGIN}"
            )
        else:
            promotion_reason = (
                f"no challenger beat champion '{CHAMPION_FAMILY}' "
                f"(test r2={champion_r2:.4f}) by margin {PROMOTION_MARGIN}"
            )

        winner_report = scored[promoted_family]
        final_model = fitted[promoted_family]
        final_r2: float = winner_report["test_r2"]
        final_mae: float = winner_report["test_mae"]

        # --- Registry-equivalent: compare the new champion to the incumbent --- #
        # We have no mlflow registry; the previous run's persisted champion r2
        # plays the role of the 'champion' alias's metric. The new model is
        # "promoted" (i.e. worth exporting as the live champion) when it beats
        # the incumbent by PROMOTION_MARGIN, or when there is no incumbent.
        incumbent_r2: float | None = _read_prior_champion_r2()
        promote_over_incumbent: bool = (
            incumbent_r2 is None or final_r2 > incumbent_r2 + PROMOTION_MARGIN
        )
        if incumbent_r2 is None:
            incumbent_decision = "no prior champion on disk; exporting new model"
        elif promote_over_incumbent:
            incumbent_decision = (
                f"new champion test r2={final_r2:.4f} beats incumbent "
                f"{incumbent_r2:.4f} by > {PROMOTION_MARGIN}"
            )
        else:
            incumbent_decision = (
                f"new champion test r2={final_r2:.4f} did NOT beat incumbent "
                f"{incumbent_r2:.4f} by {PROMOTION_MARGIN}; re-exporting anyway "
                "(no registry to gate on)"
            )

        # --- Step 6 (print): R2 + MAE for the chosen champion ---------------- #
        print("\n=== CHAMPION TEST METRICS ===")
        print(f"Promoted family : {promoted_family}")
        print(f"Promotion reason: {promotion_reason}")
        print(f"Vs incumbent    : {incumbent_decision}")
        print(f"Test R2  : {final_r2:.6f}")
        print(f"Test MAE : {final_mae:.6f}")

        # --- Step 7 (export): save champion model to joblib ------------------ #
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(final_model, MODEL_PATH)
        print(f"\nSaved champion model -> {MODEL_PATH}")

        # --- Step 8: write the training report ------------------------------- #
        report_payload: dict[str, Any] = {
            "winner": promoted_family,
            "champion_family": CHAMPION_FAMILY,
            "promotion_margin": PROMOTION_MARGIN,
            "promotion_decision": promotion_reason,
            "incumbent_champion_test_r2": incumbent_r2,
            "promoted_over_incumbent": promote_over_incumbent,
            "incumbent_decision": incumbent_decision,
            "primary_metric": SCORING,
            "champion_test_r2": final_r2,
            "champion_test_mae": final_mae,
            "candidates": candidate_reports,
            "feature_mapping_spec_to_csv": FEATURE_MAPPING,
            "schema_feature_order": SCHEMA_FEATURES,
            "csv_feature_order": FEATURES,
            "target_csv_column": TARGET,
            "rows_dropped_null_features": rows_dropped_features,
            "data_audit": audit,
            "split_fingerprint": split_fingerprint,
            "skipped_families": skipped,
            "search_config": {
                "strategy": "optuna",
                "budget": SEARCH_BUDGET,
                "per_family_trials": per_family_trials,
                "time_budget_minutes": TIME_BUDGET_MINUTES,
                "cv_folds": CV_FOLDS,
                "scoring": SCORING,
            },
        }
        _write_json(REPORT_PATH, report_payload)
        print(f"Wrote training report -> {REPORT_PATH}")

        # --- Final MLflow logging on the parent run -------------------------- #
        # Per-slice metrics: report test r2 by terciles of elevation so we can
        # see whether the model underperforms in any elevation band.
        elev_terciles = pd.qcut(
            x_test["Elev"],
            q=3,
            labels=["low_elev", "mid_elev", "high_elev"],
            duplicates="drop",
        )
        final_preds = final_model.predict(x_test)
        slice_metrics: dict[str, dict[str, float]] = {}
        for band in elev_terciles.cat.categories:
            mask = (elev_terciles == band).to_numpy()
            if mask.sum() >= 2:
                slice_metrics[str(band)] = {
                    "r2": float(r2_score(y_test[mask], final_preds[mask])),
                    "mae": float(mean_absolute_error(y_test[mask], final_preds[mask])),
                }

        ml_tracking.log_metrics_with_slices(
            overall={
                "test_r2": final_r2,
                "test_mae": final_mae,
                # Spec-required top-level metric keys.
                "r2": final_r2,
                "mae": final_mae,
            },
            slices=slice_metrics,
        )

        # Save the champion model + its inference schema sidecar to disk. trackio
        # has no artifact-upload API, so log_model serializes to models/ and the
        # run config / training_report.json point at those files.
        input_example = x_test.head(5)
        ml_tracking.log_model(
            model=final_model,
            artifact_path="champion_model",
            input_example=input_example,
        )
        ml_tracking.log_artifacts([SCHEMA_PATH, REPORT_PATH, MODEL_PATH])

    print("\nDone.")


if __name__ == "__main__":
    # Runnable from the project root: `python src/ml_engine.py`.
    train_and_export_model("data/WF_Data_V3.csv")
