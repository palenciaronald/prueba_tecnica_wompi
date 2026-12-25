"""Training: raw CSV -> artifact + metadata, in a single call."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

import pricerange
from pricerange.config import ROOT, load_config
from pricerange.data import load_raw, make_folds, make_split
from pricerange.evaluation import evaluate_predictions
from pricerange.modeling.calibration import TemperatureCalibrated, apply_temperature, fit_temperature
from pricerange.modeling.pipeline import build_pipeline, load_selection
from pricerange.monitoring.drift import build_reference


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _cv_cost(y, oof: np.ndarray, folds) -> float:
    """Business cost per 1,000 of the cost rule on the out-of-fold predictions (calibration cross-fitted)."""
    from pricerange.modeling.tournament import business_metrics

    return business_metrics(y, oof, folds)["cost_per_1000"]


def effective_params(model) -> dict:
    """Hyperparameters actually used by an estimator or fitted pipeline (library defaults included), JSON-safe.

    Unwraps the pipeline's last step and the project's wrappers (ordinal, rounded regression, calibration).
    """
    from pricerange.modeling.calibration import TemperatureCalibrated
    from pricerange.modeling.ordinal import OrdinalClassifier, RoundedRegressor

    est = model
    while True:
        if isinstance(est, TemperatureCalibrated):
            est = est.pipeline
        elif hasattr(est, "steps"):
            est = est.steps[-1][1]
        elif isinstance(est, OrdinalClassifier | RoundedRegressor):
            est = est.estimator
        elif hasattr(est, "estimator") and type(est).__name__ == "ColumnSubset":
            est = est.estimator
        else:
            break
    params = est.get_params(deep=False)
    return {k: v for k, v in sorted(params.items()) if isinstance(v, str | int | float | bool) or v is None}


def _git_dirty() -> bool | None:
    """True when the working tree has uncommitted changes (the commit alone would not reproduce the model)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src", "config"], cwd=ROOT, capture_output=True,
                             text=True, check=True)
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def artifact_paths(model_dir: str | Path | None = None) -> tuple[Path, Path]:
    cfg = load_config("model")["artifacts"]
    if model_dir:
        d = Path(model_dir)
        return d / Path(cfg["model_path"]).name, d / Path(cfg["metadata_path"]).name
    return ROOT / cfg["model_path"], ROOT / cfg["metadata_path"]


def train(data_path: str | Path | None = None, model_dir: str | Path | None = None) -> dict:
    """Fit on the 80% training partition and save ``model.joblib`` and ``metadata.json``."""
    data_cfg = load_config("data")
    sel = load_selection()
    df = load_raw(data_path)
    train_df, _test = make_split(df)  # the 20% hold-out (test and simulated production) never fits
    train_df = train_df.reset_index(drop=True)
    classes = data_cfg["class_order"]
    y = train_df[data_cfg["target"]].map({c: i for i, c in enumerate(classes)}).to_numpy()

    folds = make_folds(train_df[data_cfg["target"]])
    oof = np.zeros((len(train_df), 5))
    for tr, va in folds:
        fold_model = clone(build_pipeline(sel)).fit(train_df.iloc[tr], y[tr])
        oof[va] = fold_model.predict_proba(train_df.iloc[va])
    # Calibration: one temperature learned on the out-of-fold predictions (never on data the model was fitted on).
    temperature = fit_temperature(oof, y)
    oof_cal = apply_temperature(oof, temperature)
    cv_metrics = evaluate_predictions(y, oof_cal)
    cv_metrics_uncalibrated = evaluate_predictions(y, oof)
    cv_cost = _cv_cost(y, oof, folds)

    pipe = build_pipeline(sel).fit(train_df, y)
    model = TemperatureCalibrated(pipe, temperature)
    now = datetime.now(UTC)
    metadata = {
        "version": f"{pricerange.__version__}-{now:%Y%m%d}",
        "created_at": now.isoformat(timespec="seconds"),
        "seed": data_cfg["seed"],
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "model": sel["model"],
        "text": sel["text"],
        "features": list(pipe["features"].feature_names_),
        "variant": sel.get("variant"),
        "params": effective_params(model),
        "class_order": classes,
        "n_train": int(len(train_df)),
        "cv_metrics": cv_metrics,
        "cv_metrics_uncalibrated": cv_metrics_uncalibrated,
        "cv_cost_per_1000": cv_cost,
        "calibration": {"method": "temperature", "temperature": temperature},
        "business": {k: v for k, v in load_config("business").items() if k != "sensitivity"},
        "reference_distributions": build_reference(train_df, oof_cal),
        "feature_groups": list(pipe["features"].active_groups_),
        "dropped_features": list(pipe["features"].drop_),
    }
    model_path, meta_path = artifact_paths(model_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
