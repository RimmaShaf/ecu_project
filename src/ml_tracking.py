"""
ml_tracking.py — thin, standardized trackio logging wrapper.

All experiment code MUST go through these helpers instead of calling
trackio.log directly. This keeps run metadata complete and consistent:
every run logs its seed, its params, and (optionally) per-slice metrics,
the model (saved via joblib), and arbitrary artifacts.

Why a wrapper? Calling trackio.log scattered across a training script
makes it easy to forget the seed, the config, or the model file.
Centralizing them here makes "complete metadata" the default.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import joblib
import numpy as np

# trackio is a local-first, W&B-compatible experiment tracker. It is a hard
# dependency of the experiment workflow.
import trackio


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
    project: str = "bushfire-severity",
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> Iterator[Any]:
    """Open a trackio run, log params/tags/seed up front, and yield the run.

    The seed is always logged in the run config so a run can be reproduced
    exactly. Trackio's `config` is the analogue of MLflow params: a flat
    dict of static run-level settings.
    """
    config: dict[str, Any] = {}
    if params:
        config.update(dict(params))
    if seed is not None:
        config["seed"] = seed

    # The installed trackio (0.27) has no `tags` argument on init. Tags are
    # therefore folded into the run config under a dedicated namespace so the
    # metadata is still recorded and searchable in the dashboard.
    if tags:
        config["tags"] = {str(k): str(v) for k, v in tags.items()}

    run = trackio.init(
        project=project,
        name=run_name,
        config=config,
    )
    try:
        yield run
    finally:
        trackio.finish()


def log_metrics_with_slices(
    overall: Mapping[str, float],
    slices: Mapping[str, Mapping[str, float]] | None = None,
    step: int | None = None,
) -> None:
    """Log overall metrics plus optional per-slice metrics.

    ``slices`` is a mapping of slice_name -> {metric_name: value}. Each slice
    metric is logged as ``slice__{slice_name}__{metric_name}`` so slices stay
    grouped and greppable in the trackio dashboard.
    """
    payload: dict[str, float] = {name: float(v) for name, v in overall.items()}
    if slices:
        for slice_name, slice_metrics in slices.items():
            for metric_name, value in slice_metrics.items():
                key = f"slice__{slice_name}__{metric_name}"
                payload[key] = float(value)
    trackio.log(payload, step=step)


def log_model(
    model: Any,
    artifact_path: str,
    input_example: Any,
    predictions: Any | None = None,
    registered_model_name: str | None = None,  # kept for call-site compatibility
) -> str:
    """Save a sklearn-compatible model to disk and log it as a trackio artifact.

    Trackio does not provide a framework-aware model logger like mlflow.sklearn,
    so we serialize the model with joblib and log the file. We also write a
    sidecar ``<artifact_path>.schema.json`` capturing the input example's column
    order and the prediction dtype — this prevents silent schema drift between
    training and inference, which was previously enforced by mlflow's
    ``infer_signature``.
    """
    if predictions is None:
        predictions = model.predict(input_example)

    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{artifact_path}.joblib"
    schema_path = out_dir / f"{artifact_path}.schema.json"

    joblib.dump(model, model_path)

    # Capture a minimal signature: input columns (if available) + prediction dtype.
    input_columns: list[str] | None = None
    if hasattr(input_example, "columns"):
        input_columns = list(input_example.columns)
    schema = {
        "input_columns": input_columns,
        "prediction_dtype": str(np.asarray(predictions).dtype),
        "registered_model_name": registered_model_name,
    }
    schema_path.write_text(json.dumps(schema, indent=2))

    # The installed trackio has no artifact upload API, so the model + schema
    # live on disk under models/ and are referenced from the run config /
    # training_report.json rather than uploaded to the tracker.
    log_artifacts([str(model_path), str(schema_path)])
    return str(model_path)


def log_artifacts(paths: Sequence[str]) -> None:
    """Record local artifact paths for the current run.

    trackio 0.27 exposes no file-upload API, so we cannot attach binaries to a
    run the way mlflow's ``log_artifact`` did. The canonical artifacts already
    live on disk under ``models/``; here we simply log their relative paths as a
    metric-free breadcrumb so the run still points at them.
    """
    existing = [p for p in paths if os.path.exists(p)]
    if existing:
        trackio.log({"artifacts": ", ".join(existing)})
