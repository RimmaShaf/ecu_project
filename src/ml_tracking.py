"""
ml_tracking.py — thin, standardized MLflow logging wrapper.

All experiment code MUST go through these helpers instead of calling
mlflow.log_* directly. This keeps run metadata complete and consistent:
every run logs its seed, its params, and (optionally) per-slice metrics,
the model with a signature + input example, and arbitrary artifacts.

Why a wrapper? Calling mlflow.log_metric / log_param scattered across a
training script makes it easy to forget the signature, the input example,
or the seed. Centralizing them here makes "complete metadata" the default.
"""

from __future__ import annotations

import contextlib
import os
import random
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

# mlflow is imported lazily-friendly at module load; the wrapper assumes it is
# installed (it is a hard dependency of the experiment workflow).
import mlflow
from mlflow.models.signature import infer_signature


def set_seeds(seed: int) -> int:
    """Set every RNG we touch (python, numpy) to make a run reproducible.

    Returns the seed so the caller can log it on the run.
    """
    random.seed(seed)
    np.random.seed(seed)
    # PYTHONHASHSEED only affects new interpreters, but we set it for completeness.
    os.environ["PYTHONHASHSEED"] = str(seed)
    return seed


@contextlib.contextmanager
def track_run(
    run_name: str,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    seed: int | None = None,
    nested: bool = False,
) -> Iterator[Any]:
    """Open an MLflow run, log params/tags/seed up front, and yield the run.

    Use one parent run for a sweep, then ``track_run(..., nested=True)`` per
    trial. The seed is always logged so a run can be reproduced exactly.
    """
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        if seed is not None:
            # Log the seed both as a param (searchable) and an explicit tag.
            mlflow.log_param("seed", seed)
            mlflow.set_tag("seed", seed)
        if params:
            mlflow.log_params(dict(params))
        if tags:
            mlflow.set_tags(dict(tags))
        yield run


def log_metrics_with_slices(
    overall: Mapping[str, float],
    slices: Mapping[str, Mapping[str, float]] | None = None,
    step: int | None = None,
) -> None:
    """Log overall metrics plus optional per-slice metrics.

    ``slices`` is a mapping of slice_name -> {metric_name: value}. Each slice
    metric is logged as ``slice__{slice_name}__{metric_name}`` so slices stay
    grouped and greppable in the MLflow UI.
    """
    for name, value in overall.items():
        mlflow.log_metric(name, float(value), step=step)
    if slices:
        for slice_name, slice_metrics in slices.items():
            for metric_name, value in slice_metrics.items():
                key = f"slice__{slice_name}__{metric_name}"
                mlflow.log_metric(key, float(value), step=step)


def log_model(
    model: Any,
    artifact_path: str,
    input_example: Any,
    predictions: Any | None = None,
    registered_model_name: str | None = None,
) -> Any:
    """Log a sklearn-compatible model with an inferred signature + input example.

    Always passing a signature and input example prevents silent schema drift
    between training and inference.
    """
    if predictions is None:
        predictions = model.predict(input_example)
    signature = infer_signature(input_example, predictions)
    return mlflow.sklearn.log_model(
        sk_model=model,
        name=artifact_path,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
    )


def log_artifacts(paths: Sequence[str]) -> None:
    """Log a list of local files as run artifacts (skips missing paths)."""
    for path in paths:
        if os.path.exists(path):
            mlflow.log_artifact(path)
