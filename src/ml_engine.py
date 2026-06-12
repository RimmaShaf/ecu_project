"""Model training engine for Wooroloo bushfire severity prediction.

Trains a RandomForestRegressor to predict burn severity (RBR_F1) from
topographic, fuel and weather features, evaluates it with shuffled
cross-validation, and exports the fitted model to models/ for the
Streamlit app.

An honest note baked into this engine: point-level burn severity in this
single fire is only weakly predictable (CV R^2 ~ 0.14). The CSV rows are
spatially ordered, so cross-validation MUST shuffle — unshuffled folds
amount to spatial extrapolation and score far below zero.

Run with:  python -m src.ml_engine
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

from src.data_pipeline import FEATURES, PROJECT_ROOT, get_features_and_target, load_data

MODEL_DIR: Path = PROJECT_ROOT / "models"
MODEL_PATH: Path = MODEL_DIR / "severity_rf.joblib"

# Fixed seed so fold assignment and forest construction are reproducible.
RANDOM_STATE: int = 42
N_FOLDS: int = 5


@dataclass(frozen=True)
class EvalReport:
    """Cross-validated metrics, with a mean-baseline RMSE for context."""

    r2: float
    rmse: float
    mae: float
    baseline_rmse: float
    n_samples: int
    n_folds: int


def build_model() -> RandomForestRegressor:
    """The single model definition used for both evaluation and deployment.

    min_samples_leaf=10 regularises fairly hard: with only 1,000 points and
    a weak signal, deeper trees just memorise noise (verified by CV sweep).
    """
    return RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def evaluate_model(X: pd.DataFrame, y: pd.Series) -> EvalReport:
    """Score the model with shuffled K-fold cross-validation.

    Every prediction is made by a model that never saw that point, and
    every point gets predicted exactly once — a far more stable estimate
    than a single train/test split on a noisy 1,000-point dataset.
    """
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_pred: np.ndarray = cross_val_predict(build_model(), X, y, cv=cv, n_jobs=-1)

    # Always-predict-the-mean baseline: any useful model must beat this.
    baseline_rmse: float = root_mean_squared_error(y, np.full(len(y), y.mean()))

    return EvalReport(
        r2=r2_score(y, y_pred),
        rmse=root_mean_squared_error(y, y_pred),
        mae=mean_absolute_error(y, y_pred),
        baseline_rmse=baseline_rmse,
        n_samples=len(y),
        n_folds=N_FOLDS,
    )


def feature_importances(model: RandomForestRegressor) -> pd.DataFrame:
    """Return impurity-based feature importances, most important first."""
    importance_df = pd.DataFrame(
        {"feature": FEATURES, "importance": model.feature_importances_}
    )
    return importance_df.sort_values("importance", ascending=False).reset_index(
        drop=True
    )


def save_model(model: RandomForestRegressor, path: Path = MODEL_PATH) -> Path:
    """Persist the fitted model for the Streamlit app to load at inference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # compress=3 keeps the 400-tree forest small enough to commit to git.
    joblib.dump(model, path, compress=3)
    return path


def main() -> None:
    df = load_data()
    X, y = get_features_and_target(df)

    report = evaluate_model(X, y)
    print(f"{report.n_folds}-fold CV over {report.n_samples} points")
    print(f"R^2:   {report.r2:.3f}")
    print(f"RMSE:  {report.rmse:.4f}  (mean baseline: {report.baseline_rmse:.4f})")
    print(f"MAE:   {report.mae:.4f}")

    # The deployed model is refit on ALL data: evaluation above already
    # told us how this configuration generalises, so we don't waste 30%
    # of a small dataset on the final artifact.
    final_model = build_model().fit(X, y)

    print("\nTop drivers of burn severity:")
    print(feature_importances(final_model).head(8).to_string(index=False))

    saved_to = save_model(final_model)
    print(f"\nModel saved to {saved_to}")


if __name__ == "__main__":
    main()
