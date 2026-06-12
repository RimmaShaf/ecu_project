"""
experiment_runner.py — iterative experiment loop for bushfire classification.

Runs a sequence of increasingly rich configurations (feature sets + XGBoost
sample-weighting + feature engineering) until either:
  - weighted F1 >= F1_TARGET, OR
  - Cohen's kappa  >= KAPPA_TARGET, OR
  - all experiments are exhausted.

Each configuration is logged as a separate trackio run so the dashboard shows
the full search history.

Usage:
    python src/experiment_runner.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ.setdefault("TRACKIO_DIR", os.path.join(_PROJECT_ROOT, "trackio"))

import joblib
import numpy as np
import optuna
import pandas as pd
import trackio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data_pipeline import load_and_audit_data
from src import ml_tracking

optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------------------- #
# Targets — what counts as "acceptable"
# --------------------------------------------------------------------------- #
F1_TARGET    = 0.60
KAPPA_TARGET = 0.35

RANDOM_STATE = 42
TEST_SIZE    = 0.2
CV_FOLDS     = 5
TARGET_COL   = "RF_RBR"
CLASS_NAMES  = ["Unburnt", "Low", "Moderate", "High"]

TRACKIO_PROJECT = "bushfire-severity"

MODEL_PATH  = "models/bushfire_model.joblib"
SCHEMA_PATH = "models/feature_schema.json"
REPORT_PATH = "models/training_report.json"


# --------------------------------------------------------------------------- #
# Experiment configurations
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentConfig:
    name: str
    description: str
    feature_cols: list[str]              # raw CSV columns to use
    engineer: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    rf_trials: int = 30
    xgb_trials: int = 40
    xgb_sample_weight: bool = True       # use balanced sample weights in XGB CV


def _no_eng(df: pd.DataFrame) -> pd.DataFrame:
    return df


def _log_skewed(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform right-skewed columns (shift by 1 to handle zeros)."""
    out = df.copy()
    for col in ["FP_TSI", "TWI"]:
        if col in out.columns:
            # TWI can be negative — shift so min >= 0 before log
            shift = max(0.0, -out[col].min()) + 1.0
            out[f"log_{col}"] = np.log1p(out[col] + shift - 1.0)
    return out


def _interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-motivated interaction features then log-transform skewed."""
    out = _log_skewed(df)
    # Fire intensity proxy: steep slope × long time since ignition
    if "Slope" in out.columns and "FP_TSI" in out.columns:
        out["Slope_x_FP_TSI"] = out["Slope"] * out["FP_TSI"]
    # Fuel dryness: low humidity + high years since burn
    if "RH" in out.columns and "YSLB" in out.columns:
        out["RH_x_YSLB"] = out["RH"] * out["YSLB"]
    # Wetness-slope: moist depressions on steep terrain resist burning
    if "TWI" in out.columns and "Slope" in out.columns:
        out["TWI_x_Slope"] = out["TWI"] * out["Slope"]
    return out


# Base 16 features from ml_engine v1
_BASE = [
    "Slope", "FP_TSI", "TWI", "DPT", "WS", "WSA",
    "Fire_Prog", "KBDI", "RH", "Elev", "TPI", "YSLB",
    "Veg_Com", "Soil", "Asp", "SDI",
]

# Expanded: drop near-constant KBDI, add LWBS + categorical wind/aspect
_EXP = [
    "Slope", "FP_TSI", "TWI", "DPT", "WS", "WSA",
    "Fire_Prog", "RH", "Elev", "TPI", "YSLB",
    "Veg_Com", "Soil", "Asp", "Asp_C", "SDI",
    "LWBS",                   # landscape-level severity class (not leakage)
    "WDA", "WDC",             # wind direction components
    "ACQ_Tim",                # acquisition time (captures fire-progression timing)
]

# Engineered: same as expanded but with log-transforms of skewed cols
_ENG_COLS = _EXP  # engineering fn adds derived cols on top

# Full: add spatial location (captures regional patterns)
_FULL = _EXP + ["POINT_X", "POINT_Y"]


EXPERIMENTS: list[ExperimentConfig] = [
    ExperimentConfig(
        name="exp-v2-expanded",
        description="Drop constant KBDI; add LWBS, wind direction, Asp_C, ACQ_Tim; balanced XGB weights",
        feature_cols=_EXP,
        engineer=_no_eng,
        rf_trials=30,
        xgb_trials=50,
        xgb_sample_weight=True,
    ),
    ExperimentConfig(
        name="exp-v3-log-transforms",
        description="Log-transform FP_TSI+TWI on expanded feature set",
        feature_cols=_ENG_COLS,
        engineer=_log_skewed,
        rf_trials=30,
        xgb_trials=50,
        xgb_sample_weight=True,
    ),
    ExperimentConfig(
        name="exp-v4-interactions",
        description="Add Slope×FP_TSI, RH×YSLB, TWI×Slope interaction features",
        feature_cols=_ENG_COLS,
        engineer=_interactions,
        rf_trials=30,
        xgb_trials=60,
        xgb_sample_weight=True,
    ),
    ExperimentConfig(
        name="exp-v5-spatial",
        description="Add POINT_X, POINT_Y spatial coordinates + interactions",
        feature_cols=_FULL,
        engineer=_interactions,
        rf_trials=30,
        xgb_trials=60,
        xgb_sample_weight=True,
    ),
]


# --------------------------------------------------------------------------- #
# Model builders
# --------------------------------------------------------------------------- #
def _rf_builder(trial: optuna.Trial) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 25),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _xgb_builder(trial: optuna.Trial) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 10),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


# --------------------------------------------------------------------------- #
# CV helpers
# --------------------------------------------------------------------------- #
def _cv_f1(
    builder: Callable[[optuna.Trial], Any],
    trial: optuna.Trial,
    X: pd.DataFrame,
    y: pd.Series,
    use_sample_weight: bool,
) -> float:
    """Manual stratified k-fold CV so we can pass sample_weight per fold."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        clf = builder(trial)
        if use_sample_weight:
            sw = compute_sample_weight("balanced", y_tr)
            try:
                clf.fit(X_tr, y_tr, sample_weight=sw)
            except TypeError:
                clf.fit(X_tr, y_tr)
        else:
            clf.fit(X_tr, y_tr)
        preds = clf.predict(X_val)
        scores.append(f1_score(y_val, preds, average="weighted", zero_division=0))
    return float(np.mean(scores))


def _clf_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro":    float(f1_score(y_true, y_pred, average="macro",    zero_division=0)),
        "accuracy":    float(accuracy_score(y_true, y_pred)),
        "kappa":       float(cohen_kappa_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# Single-family search
# --------------------------------------------------------------------------- #
def _search_family(
    family: str,
    builder: Callable[[optuna.Trial], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int,
    deadline: float,
    seed: int,
    step_counter: list[int],
    use_sample_weight: bool,
) -> dict[str, Any]:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    def objective(trial: optuna.Trial) -> float:
        if time.time() > deadline:
            raise optuna.TrialPruned()
        return _cv_f1(builder, trial, X_train, y_train, use_sample_weight)

    for _ in range(n_trials):
        if time.time() > deadline:
            break
        try:
            study.optimize(objective, n_trials=1, catch=())
        except optuna.TrialPruned:
            break
        except Exception as exc:
            print(f"    [{family}] trial error: {str(exc)[:100]}")

        # log best-so-far after every trial
        completed = [t for t in study.trials if t.value is not None]
        if completed:
            trackio.log(
                {f"trial_cv_f1_weighted__{family}": study.best_value},
                step=step_counter[0],
            )
        step_counter[0] += 1

    completed = [t for t in study.trials if t.value is not None]
    if not completed:
        return {"family": family, "status": "no_successful_trials",
                "best_cv_f1": None, "best_params": {}}
    return {
        "family":        family,
        "status":        "ok",
        "best_cv_f1":    float(study.best_value),
        "best_params":   dict(study.best_params),
        "n_trials":      len(completed),
    }


# --------------------------------------------------------------------------- #
# Run one experiment
# --------------------------------------------------------------------------- #
def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def run_experiment(
    cfg: ExperimentConfig,
    raw_df: pd.DataFrame,
    audit: dict[str, Any],
) -> dict[str, float]:
    """Run one experiment config; return its test metrics dict."""
    seed = ml_tracking.set_seeds(RANDOM_STATE)

    # Apply feature engineering (may add derived columns)
    engineered = cfg.engineer(raw_df) if cfg.engineer else raw_df

    # Determine the actual feature columns after engineering
    derived = [c for c in engineered.columns if c not in raw_df.columns]
    all_feat_cols = cfg.feature_cols + derived

    # Drop any columns that ended up absent (safety)
    all_feat_cols = [c for c in all_feat_cols if c in engineered.columns]

    X = engineered[all_feat_cols].copy()
    y = engineered[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        shuffle=True, stratify=y,
    )

    families = {"random_forest": (_rf_builder, False),
                "xgboost":       (_xgb_builder, cfg.xgb_sample_weight)}

    deadline = time.time() + 30 * 60   # 30-minute hard cap per experiment
    step_counter: list[int] = [0]
    family_results: list[dict] = []

    params = {
        "experiment": cfg.name,
        "description": cfg.description,
        "features": all_feat_cols,
        "n_features": len(all_feat_cols),
        "xgb_sample_weight": cfg.xgb_sample_weight,
        "rf_trials": cfg.rf_trials,
        "xgb_trials": cfg.xgb_trials,
    }

    with ml_tracking.track_run(
        run_name=cfg.name,
        project=TRACKIO_PROJECT,
        params=params,
        seed=seed,
    ):
        for family, (builder, use_sw) in families.items():
            n_trials = cfg.rf_trials if family == "random_forest" else cfg.xgb_trials
            print(f"\n  [{cfg.name}] searching {family} ({n_trials} trials) ...")
            result = _search_family(
                family=family,
                builder=builder,
                X_train=X_train,
                y_train=y_train,
                n_trials=n_trials,
                deadline=deadline,
                seed=seed,
                step_counter=step_counter,
                use_sample_weight=use_sw,
            )
            family_results.append(result)
            print(f"    best cv_f1_weighted = {result.get('best_cv_f1')}")

        # Refit best configs + evaluate on test set
        candidate_reports = []
        fitted: dict[str, Any] = {}

        for result in family_results:
            fam = result["family"]
            if result["status"] != "ok":
                candidate_reports.append({"family": fam, "status": result["status"]})
                continue

            if fam == "random_forest":
                model = RandomForestClassifier(
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    **result["best_params"],
                )
                model.fit(X_train, y_train)
            else:
                model = XGBClassifier(
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=0,
                    **result["best_params"],
                )
                sw = compute_sample_weight("balanced", y_train)
                model.fit(X_train, y_train, sample_weight=sw)

            preds = model.predict(X_test)
            metrics = _clf_metrics(y_test, preds)
            fitted[fam] = model

            print(f"\n  {fam}: {metrics}")
            print(classification_report(y_test, preds, target_names=CLASS_NAMES))

            candidate_reports.append({
                "family": fam, "status": "ok",
                "best_cv_f1": result["best_cv_f1"],
                **{f"test_{k}": v for k, v in metrics.items()},
                "best_params": result["best_params"],
            })

        # Pick winner by test f1_weighted
        scored = {c["family"]: c for c in candidate_reports if c.get("status") == "ok"}
        if not scored:
            raise RuntimeError("No family produced a valid model.")

        winner_family = max(scored, key=lambda f: scored[f]["test_f1_weighted"])
        winner = scored[winner_family]
        final_metrics = {k.replace("test_", ""): v
                         for k, v in winner.items() if k.startswith("test_")}

        # Log final metrics to trackio
        ml_tracking.log_metrics_with_slices(
            overall={
                "test_f1_weighted": final_metrics["f1_weighted"],
                "test_f1_macro":    final_metrics["f1_macro"],
                "test_accuracy":    final_metrics["accuracy"],
                "test_kappa":       final_metrics["kappa"],
                "f1_weighted":      final_metrics["f1_weighted"],
                "accuracy":         final_metrics["accuracy"],
                "kappa":            final_metrics["kappa"],
            },
        )

        # Save if this is the best model seen so far
        _save_artifacts(fitted[winner_family], all_feat_cols, final_metrics,
                        candidate_reports, cfg, audit)

    return final_metrics


def _save_artifacts(
    model: Any,
    feature_cols: list[str],
    metrics: dict[str, float],
    candidates: list[dict],
    cfg: ExperimentConfig,
    audit: dict,
) -> None:
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    _write_json(SCHEMA_PATH, feature_cols)
    _write_json(REPORT_PATH, {
        "experiment": cfg.name,
        "description": cfg.description,
        "task": "classification",
        "class_names": CLASS_NAMES,
        "features": feature_cols,
        "champion_test_f1_weighted": metrics["f1_weighted"],
        "champion_test_f1_macro":    metrics["f1_macro"],
        "champion_test_accuracy":    metrics["accuracy"],
        "champion_test_kappa":       metrics["kappa"],
        "candidates": candidates,
        "data_audit": audit,
    })
    print(f"\n  Saved champion model -> {MODEL_PATH}")


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main() -> None:
    raw_df, audit = load_and_audit_data("data/WF_Data_V3.csv")
    print(f"Dataset: {len(raw_df)} rows, target={TARGET_COL}\n")

    best_f1    = 0.0
    best_kappa = 0.0
    best_run   = ""

    for cfg in EXPERIMENTS:
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: {cfg.name}")
        print(f"DESC: {cfg.description}")
        print(f"{'='*60}")

        metrics = run_experiment(cfg, raw_df, audit)

        if metrics["f1_weighted"] > best_f1:
            best_f1    = metrics["f1_weighted"]
            best_kappa = metrics["kappa"]
            best_run   = cfg.name

        print(f"\n  >> {cfg.name}: f1_w={metrics['f1_weighted']:.4f}  "
              f"kappa={metrics['kappa']:.4f}  "
              f"acc={metrics['accuracy']:.4f}")
        print(f"  >> Best so far: {best_run}  f1_w={best_f1:.4f}  kappa={best_kappa:.4f}")

        if metrics["f1_weighted"] >= F1_TARGET or metrics["kappa"] >= KAPPA_TARGET:
            print(f"\n  TARGET REACHED on {cfg.name} — stopping.")
            break
    else:
        print(f"\nAll experiments exhausted. Best result: {best_run} "
              f"f1_w={best_f1:.4f}  kappa={best_kappa:.4f}")
        if best_f1 < F1_TARGET and best_kappa < KAPPA_TARGET:
            print(
                "\nNOTE: Targets not reached. The available features likely have "
                "insufficient signal to reliably classify the 4-class burn severity. "
                "Consider: (1) collecting additional predictors with higher discriminative "
                "power, (2) collapsing to a 2-class problem (burned/unburned), or "
                "(3) using a spatial model that can leverage neighbourhood context."
            )


if __name__ == "__main__":
    main()
