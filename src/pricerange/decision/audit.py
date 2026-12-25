"""Audit sample: a random share of the properties that the rule did NOT send to review is reviewed anyway.

Why: the properties handled with the estimate are the ones the model finds easy, and a reviewed property may end up
with a different recorded price. Performance measured only on what is left is therefore biased. A random sample of the
not-reviewed group gives an unbiased view of how the estimate behaves on exactly the properties the business relies on,
and its review cost is part of the policy cost (``decision.cost.item_costs(..., extra_review=audit)``).
"""

from __future__ import annotations

import hashlib

import numpy as np

from pricerange.config import load_config


def _rng(seed: int, key) -> np.random.Generator:
    digest = int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, digest])


def audit_sample(reviewed, rate: float | None = None, seed: int | None = None, key="") -> np.ndarray:
    """Boolean mask of audited properties: each NOT reviewed property is drawn with probability ``rate``.

    ``key`` (for example the scoring date) makes the draw reproducible per batch and different between batches.
    Reviewed properties are never part of the sample (they are already reviewed).
    """
    cfg = load_config("business")
    rate = cfg["audit_rate"] if rate is None else rate
    seed = cfg["audit_seed"] if seed is None else seed
    reviewed = np.asarray(reviewed, dtype=bool)
    if not 0 <= rate <= 1:
        raise ValueError("audit rate must be between 0 and 1")
    draw = _rng(seed, key).random(len(reviewed)) < rate
    return draw & ~reviewed
