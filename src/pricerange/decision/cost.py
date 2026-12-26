"""Business cost of a review policy (FR-101 to FR-103).

Costs are assumptions declared in ``config/business.yaml``. A property is either reviewed (it costs
``review_cost`` and, by assumption, ends with the right range) or handled with the estimate, which costs
``C[true, predicted]``. The total is reported per 1,000 properties.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pricerange.config import load_config

N_CLASSES = 5


def cost_matrix(cfg: dict | None = None) -> np.ndarray:
    """5x5 matrix ``C[true, predicted]``: the explicit matrix if set, else built from the distance vector."""
    cfg = cfg or load_config("business")
    if cfg.get("error_cost_matrix") is not None:
        m = np.asarray(cfg["error_cost_matrix"], dtype=float)
        if m.shape != (N_CLASSES, N_CLASSES):
            raise ValueError("error_cost_matrix must be 5x5")
        return m
    by_dist = np.asarray(cfg["error_cost_by_distance"], dtype=float)
    idx = np.abs(np.subtract.outer(np.arange(N_CLASSES), np.arange(N_CLASSES)))
    return by_dist[idx]


def expected_accept_cost(proba: np.ndarray, pred: np.ndarray | None = None, cfg: dict | None = None) -> np.ndarray:
    """Expected cost of accepting the estimate: ``sum_t p(t) * C[t, pred]`` for each property."""
    proba = np.asarray(proba, dtype=float)
    pred = proba.argmax(axis=1) if pred is None else np.asarray(pred, dtype=int)
    return np.einsum("ij,ji->i", proba, cost_matrix(cfg)[:, pred])


def review_flags_cost(proba: np.ndarray, cfg: dict | None = None, capacity: float | None = None) -> np.ndarray:
    """True = detailed review. Review when the expected cost of accepting exceeds the review cost, with a
    capacity cap (``ceil(capacity * n)``), keeping the highest expected costs first."""
    cfg = cfg or load_config("business")
    proba = np.asarray(proba, dtype=float)
    n = len(proba)
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags
    cap = cfg["review_capacity"] if capacity is None else capacity
    budget = min(n, math.ceil(cap * n))
    exp = expected_accept_cost(proba, cfg=cfg)
    order = np.argsort(-exp, kind="stable")
    chosen = [i for i in order[:budget] if exp[i] > cfg["review_cost"]]
    flags[chosen] = True
    return flags


def item_costs(y, pred, flags, cfg: dict | None = None, extra_review=None) -> np.ndarray:
    """Realised cost per property: reviewed (or audited) ones cost ``review_cost``, the rest ``C[y, pred]``."""
    cfg = cfg or load_config("business")
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    reviewed = np.asarray(flags, dtype=bool)
    if extra_review is not None:
        reviewed = reviewed | np.asarray(extra_review, dtype=bool)
    c = cost_matrix(cfg)[y, pred]
    acc = cfg.get("review_accuracy", 1.0)
    review = cfg["review_cost"] + (1 - acc) * c  # an imperfect review leaves part of the error
    return np.where(reviewed, review, c)


def cost_per_1000(y, pred, flags, cfg: dict | None = None, extra_review=None) -> float:
    cfg = cfg or load_config("business")
    return float(item_costs(y, pred, flags, cfg, extra_review).mean() * cfg["per"])


def bootstrap_ci(values, cfg: dict | None = None, stat=np.mean) -> tuple[float, float]:
    """Percentile bootstrap interval of ``stat`` over properties, scaled to the reporting unit."""
    cfg = cfg or load_config("business")
    b = cfg["bootstrap"]
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(b["seed"])
    idx = rng.integers(0, len(values), size=(b["n_resamples"], len(values)))
    stats = stat(values[idx], axis=1) * cfg["per"]
    lo, hi = np.quantile(stats, [(1 - b["level"]) / 2, 1 - (1 - b["level"]) / 2])
    return float(lo), float(hi)


RANDOM_REVIEW = "revisar al azar"


def compare_policies(y, proba, extra: dict[str, np.ndarray] | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Cost per 1,000 (with bootstrap interval) of: review everything, review nothing, the iteration-1 rule
    (lowest confidence, 30%), and the cost rule. ``extra`` adds named flag arrays."""
    from pricerange.decision.policy import review_flags

    cfg = cfg or load_config("business")
    y = np.asarray(y, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = proba.argmax(axis=1)
    policies = {
        "revisar todo": np.ones(len(y), dtype=bool),
        "no revisar nada": np.zeros(len(y), dtype=bool),
        "regla de menor confianza": review_flags(pred, proba.max(axis=1), load_config("decision")),
        "regla de costo esperado": review_flags_cost(proba, cfg),
    }
    policies.update(extra or {})
    costs = {name: (flags, item_costs(y, pred, flags, cfg)) for name, flags in policies.items()}
    # Same capacity as the cost rule but picked at random: each property is reviewed with probability ``capacity``.
    cap = cfg["review_capacity"]
    costs[RANDOM_REVIEW] = (None, cap * costs["revisar todo"][1] + (1 - cap) * costs["no revisar nada"][1])
    rows = []
    for name, (flags, ic) in costs.items():
        lo, hi = bootstrap_ci(ic, cfg)
        kept = np.ones(len(y), dtype=bool) if flags is None else ~flags
        rows.append({
            "politica": name,
            "revisados": cap if flags is None else float(np.mean(flags)),
            "costo_por_1000": float(ic.mean() * cfg["per"]),
            "ic_bajo": lo, "ic_alto": hi,
            "acierto_no_revisados": float(np.mean(pred[kept] == y[kept])) if kept.any() else float("nan"),
        })
    return pd.DataFrame(rows)


def sensitivity_grid(y, proba, cfg: dict | None = None) -> pd.DataFrame:
    """Cost per 1,000 of the cost rule across review cost, capacity and error scale (the assumptions)."""
    cfg = cfg or load_config("business")
    y = np.asarray(y, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = proba.argmax(axis=1)
    rows = []
    s = cfg["sensitivity"]
    base = np.asarray(cfg["error_cost_by_distance"], dtype=float)
    for scale in s["error_scale"]:
        for rc in s["review_cost"]:
            for cap in s["review_capacity"]:
                c2 = {**cfg, "review_cost": rc, "error_cost_by_distance": list(base * scale),
                      "error_cost_matrix": None}
                if cfg.get("error_cost_matrix") is not None:
                    c2["error_cost_matrix"] = (np.asarray(cfg["error_cost_matrix"]) * scale).tolist()
                flags = review_flags_cost(proba, c2, capacity=cap)
                rows.append({
                    "error_scale": scale, "review_cost": rc, "capacity": cap,
                    "revisados": float(flags.mean()),
                    "costo_regla": cost_per_1000(y, pred, flags, c2),
                    "costo_revisar_todo": rc * cfg["per"],
                    "costo_no_revisar": cost_per_1000(y, pred, np.zeros(len(y), bool), c2),
                })
    out = pd.DataFrame(rows)
    out["mejor_alternativa"] = out[["costo_revisar_todo", "costo_no_revisar"]].min(axis=1)
    out["regla_gana"] = out.costo_regla < out.mejor_alternativa
    return out


def value_breakdown(policies: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Split each policy cost into review and errors, and value it against reviewing at random.

    Reviewing everything breaks the capacity limit, so the reference is a random review of the same capacity.

    ``policies`` is the output of :func:`compare_policies` (columns ``politica``, ``revisados``, ``costo_por_1000``).
    All columns are per ``cfg["per"]`` properties except the yearly one, which uses ``cfg["money_example"]``.
    """
    cfg = cfg or load_config("business")
    money, per = cfg["money_example"], cfg["per"]
    review = policies["revisados"] * per * cfg["review_cost"]
    total = policies["costo_por_1000"]
    saving = total[policies["politica"] == RANDOM_REVIEW].iloc[0] - total
    units = money["review_cost_cop"] / cfg["review_cost"]
    yearly = saving * money["batch_size"] / per * money["batches_per_year"] * units / 1e6
    return pd.DataFrame({
        "politica": policies["politica"],
        "costo de revisar": review,
        "costo de equivocarse": total - review,
        "costo total": total,
        "ahorro vs. revisar al azar": saving,
        "ahorro al año (millones COP, ilustrativo)": yearly,
    })
