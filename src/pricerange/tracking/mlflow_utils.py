"""Local MLflow tracking (SQLite). Only notebooks, the training scripts and the DAGs import this module.

Prediction (``predict``) never imports it: scoring does not need MLflow. Nothing here logs data rows, only
parameters, metrics, tags and a fingerprint of the data (a hash of the ``uid`` list).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import mlflow
import pandas as pd

from pricerange.config import ROOT

TRACKING_DIR = ROOT / "tracking"
DEFAULT_DB = TRACKING_DIR / "mlflow.db"
ARTIFACT_DIR = TRACKING_DIR / "mlartifacts"


def configure_mlflow(db_path: str | Path | None = None) -> str:
    """Point tracking and registry to a local SQLite file and return its URI."""
    db = Path(db_path) if db_path else DEFAULT_DB
    db.parent.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return uri


def set_experiment(name: str, artifact_dir: str | Path | None = None) -> str:
    """Create or activate an experiment whose artifacts live inside ``tracking/`` (not in the cwd)."""
    root = Path(artifact_dir) if artifact_dir else ARTIFACT_DIR
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        mlflow.create_experiment(name, artifact_location=(root / name).resolve().as_uri())
    mlflow.set_experiment(name)
    return name


def data_fingerprint(frame: pd.DataFrame, id_column: str = "uid") -> str:
    """Short hash of the sorted ids plus the shape: identifies the data used without storing any row."""
    ids = ",".join(map(str, sorted(frame[id_column].tolist())))
    return hashlib.sha256(f"{frame.shape}|{ids}".encode()).hexdigest()[:12]


def _git_commit() -> str:
    from pricerange.modeling.train import _git_commit as commit

    return commit() or "unknown"


def log_run(
    run_name: str,
    params: dict,
    metrics: dict,
    tags: dict | None = None,
    per_fold: pd.DataFrame | None = None,
    nested: bool = False,
    fingerprint: str | None = None,
) -> str:
    """Log one run: effective parameters, summary metrics, per-fold metrics (as steps), commit and data fingerprint."""
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.log_params({k: ("None" if v is None else str(v)[:250]) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None and pd.notna(v)})
        if per_fold is not None:
            for _, row in per_fold.iterrows():
                step = int(row["fold"])
                for col in per_fold.columns:
                    if col != "fold" and pd.api.types.is_numeric_dtype(per_fold[col]):
                        mlflow.log_metric(f"fold_{col}", float(row[col]), step=step)
        mlflow.set_tags({"git_commit": _git_commit(), **({"data_fingerprint": fingerprint} if fingerprint else {}),
                         **(tags or {})})
        return run.info.run_id


def runs_table(experiment: str, filter_string: str = "") -> pd.DataFrame:
    """All runs of an experiment as a flat frame (params, metrics and tags as columns)."""
    return mlflow.search_runs(experiment_names=[experiment], filter_string=filter_string)


def reset_experiment(name: str) -> None:
    """Delete every run of an experiment so that re-running a notebook does not duplicate results."""
    exp = mlflow.get_experiment_by_name(name)
    if exp is not None:
        for run_id in mlflow.search_runs(experiment_ids=[exp.experiment_id], output_format="list"):
            mlflow.delete_run(run_id.info.run_id)
