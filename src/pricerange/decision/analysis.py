"""Offline analysis of the review policy, using out-of-fold predictions only (never the test set)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from pricerange.config import load_config
from pricerange.data import make_folds
from pricerange.modeling.pipeline import build_pipeline


def oof_proba(train_df: pd.DataFrame, y: np.ndarray, selection: dict | None = None) -> np.ndarray:
    out = np.zeros((len(train_df), 5))
    for tr, va in make_folds(train_df[load_config("data")["target"]]):
        model = clone(build_pipeline(selection)).fit(train_df.iloc[tr], y[tr])
        out[va] = model.predict_proba(train_df.iloc[va])
    return out


def coverage_curve(y, proba, capacities=(0.1, 0.2, 0.3, 0.4, 0.5), forced_classes=()) -> pd.DataFrame:
    """Accuracy of the non-reviewed group as the review capacity grows."""
    from pricerange.decision.policy import review_flags

    y = np.asarray(y)
    pred, conf = proba.argmax(1), proba.max(1)
    classes = load_config("data")["class_order"]
    rows = []
    for cap in capacities:
        cfg = {"review_capacity": cap, "always_review_classes": [classes[i] for i in forced_classes],
               "confidence_threshold": None}
        rev = review_flags(pred, conf, cfg)
        keep = ~rev
        rows.append({
            "capacity": cap, "reviewed": rev.mean(), "kept_accuracy": float(np.mean(pred[keep] == y[keep])),
            "kept_within1": float(np.mean(np.abs(pred[keep] - y[keep]) <= 1)),
            "kept_rank_error": float(np.mean(np.abs(pred[keep] - y[keep]))),
            "reviewed_accuracy": float(np.mean(pred[rev] == y[rev])),
            "overall_accuracy": float(np.mean(pred == y)),
        })
    return pd.DataFrame(rows)
