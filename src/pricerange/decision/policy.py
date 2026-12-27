"""Review policy: which properties get a detailed review and which are handled with the estimate.

Evidence (reports/decision_framework.md): on out-of-fold predictions, forcing every predicted
``650000+`` into review sends the best-predicted class to review and leaves the non-reviewed group
less accurate than average (the acceptance criterion fails). The default is therefore lowest-confidence first, with
``always_review_classes`` available as a business override.
"""

from __future__ import annotations

import math

import numpy as np

from pricerange.config import load_config


def review_flags(pred: np.ndarray, confidence: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Boolean array, True = detailed review.

    Priority: predicted classes in ``always_review_classes`` (if any), then lowest confidence.
    At most ``ceil(review_capacity * n)`` properties are flagged; when ``confidence_threshold`` is
    set, properties with confidence at or above it are not flagged unless their class is forced.
    """
    cfg = cfg or load_config("decision")
    pred = np.asarray(pred, dtype=int)
    conf = np.asarray(confidence, dtype=float)
    n = len(pred)
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags
    budget = math.ceil(cfg["review_capacity"] * n)
    order_classes = load_config("data")["class_order"]
    forced = [order_classes.index(c) for c in cfg.get("always_review_classes") or []]
    is_forced = np.isin(pred, forced)
    thr = cfg.get("confidence_threshold")
    eligible = is_forced | (conf < thr if thr is not None else np.ones(n, dtype=bool))
    order = np.lexsort((conf, ~is_forced))  # forced classes first, then ascending confidence
    chosen = [i for i in order if eligible[i]][:budget]
    flags[chosen] = True
    return flags
