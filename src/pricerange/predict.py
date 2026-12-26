"""Single inference entry point, shared by the CLI and the Streamlit app."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pricerange.config import load_config
from pricerange.data import validate_frame
from pricerange.decision.audit import audit_sample
from pricerange.decision.cost import expected_accept_cost, review_flags_cost
from pricerange.modeling.train import artifact_paths

OUTPUT_COLUMNS = [
    "uid", "priceRange", "p_0", "p_1", "p_2", "p_3", "p_4", "confidence", "expected_cost", "needs_review",
    "audit_sample", "model_version", "scoring_date",
]


def load_artifact(model_dir: str | Path | None = None):
    model_path, meta_path = artifact_paths(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}. Run the train command first.")
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))


def predict_frame(
    df: pd.DataFrame,
    model_dir: str | Path | None = None,
    scoring_date: date | str | None = None,
    artifact: tuple | None = None,
) -> pd.DataFrame:
    """Validate ``df`` against the input schema and return one prediction row per ``uid``."""
    df = validate_frame(df, with_target=False)
    pipe, meta = artifact or load_artifact(model_dir)
    classes = load_config("data")["class_order"]
    scoring_date = str(scoring_date or date.today())
    if len(df) == 0:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    proba = pipe.predict_proba(df)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    out = pd.DataFrame({"uid": df["uid"].to_numpy(), "priceRange": [classes[i] for i in pred]})
    for k in range(proba.shape[1]):
        out[f"p_{k}"] = np.round(proba[:, k], 6)
    out["confidence"] = np.round(conf, 6)
    out["expected_cost"] = np.round(expected_accept_cost(proba), 4)
    out["needs_review"] = review_flags_cost(proba)
    out["audit_sample"] = audit_sample(out["needs_review"].to_numpy(), key=scoring_date)
    out["model_version"] = meta["version"]
    out["scoring_date"] = scoring_date
    return out[OUTPUT_COLUMNS]
