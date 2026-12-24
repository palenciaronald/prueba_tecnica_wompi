"""Review policy: which properties get a detailed review and which are handled with the estimate."""

from __future__ import annotations

import math

import numpy as np

from pricerange.config import load_config


def review_flags(pred: np.ndarray, confidence: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Boolean array, True = detailed review. Batch-relative: fills the configured capacity.

    Priority: predicted classes in ``always_review_classes`` first, then lowest confidence.
    """
    cfg = cfg or load_config("decision")
    pred = np.asarray(pred, dtype=int)
    conf = np.asarray(confidence, dtype=float)
    n = len(pred)
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags
    budget = math.ceil(cfg["review_capacity"] * n)
    always = {load_config("data")["class_order"].index(c) for c in cfg["always_review_classes"]}
    is_top = np.isin(pred, list(always))
    order = np.lexsort((conf, ~is_top))  # top classes first, then ascending confidence
    flags[order[:budget]] = True
    return flags
