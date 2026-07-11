"""
src/components/experiment_tracker.py
--------------------------------------
Thin MLflow wrapper used by graph_ml.py and topic_modeling.py (and available
to any other component) for lightweight, LOCAL-ONLY experiment tracking.

Design decisions
-----------------
- **Local tracking store only**: tracking URI is set to a ``mlruns/``
  directory at the project root. No remote tracking server, no network
  calls — this is just structured logging to disk, so it stays as cheap
  as writing to a file.
- **Best-effort, never fatal**: if ``mlflow`` isn't installed, or logging
  fails for any reason, callers get a context manager that yields ``None``
  and the surrounding pipeline continues normally. Experiment tracking
  should never be the reason a pipeline run fails.
- **One run per call**: ``mlflow_run()`` is a context manager — params are
  logged automatically on entry; the caller logs metrics/artifacts inside
  the `with` block via the yielded mlflow module object.

Usage
-----
    from src.components.experiment_tracker import mlflow_run

    with mlflow_run(run_name="graph_ml_node2vec", params={"dimensions": 64}) as mlf:
        if mlf is not None:
            mlf.log_metric("node_count", 131)

View results locally with:
    mlflow ui --backend-store-uri <PROJECT_ROOT>/mlruns
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"
EXPERIMENT_NAME: str = "research_paper_assistant"


@contextmanager
def mlflow_run(
    run_name: str,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> Iterator[Any]:
    """Context manager wrapping an MLflow run against a local tracking store.

    Yields the ``mlflow`` module itself (so callers can call
    ``mlf.log_metric(...)``, ``mlf.log_artifact(...)``, etc.) — or ``None``
    if MLflow isn't installed / couldn't be initialised, in which case the
    caller should simply skip logging.

    Parameters
    ----------
    run_name:
        Human-readable name for this run (shown in the MLflow UI).
    params:
        Flat dict of hyperparameters to log at run start.
    tags:
        Optional flat dict of tags (e.g. {"component": "graph_ml"}).
    """
    try:
        import mlflow
    except ImportError:
        logger.warning(
            "mlflow not installed — skipping experiment tracking for run '%s'. "
            "Run: pip install mlflow",
            run_name,
        )
        yield None
        return

    try:
        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"file:{MLRUNS_DIR}")
        mlflow.set_experiment(EXPERIMENT_NAME)
    except Exception as exc:
        logger.warning("Could not initialise MLflow tracking store: %s", exc)
        yield None
        return

    try:
        with mlflow.start_run(run_name=run_name) as run:
            if tags:
                mlflow.set_tags(tags)
            if params:
                mlflow.log_params(params)
            logger.info("MLflow run started | name=%s | run_id=%s", run_name, run.info.run_id)
            yield mlflow
    except Exception as exc:
        # Tracking failures must never break the calling pipeline.
        logger.warning("MLflow run '%s' failed (continuing without tracking): %s", run_name, exc)
        yield None