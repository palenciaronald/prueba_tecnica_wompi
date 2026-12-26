"""Error metrics by group with bootstrap intervals, paired cost differences and the decision rule."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from pricerange.config import load_config

N_CLASSES = 5


def fast_qwk(y: np.ndarray, p: np.ndarray, n_classes: int = N_CLASSES) -> float:
    """Quadratic weighted kappa from the confusion counts (same value as ``metrics.qwk``, cheap to bootstrap)."""
    obs = np.bincount(y * n_classes + p, minlength=n_classes**2).reshape(n_classes, n_classes).astype(float)
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    w = (np.subtract.outer(np.arange(n_classes), np.arange(n_classes)) ** 2).astype(float)
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den > 0 else float("nan")


def fast_ece(conf: np.ndarray, hit: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-count bins of the confidence."""
    order = np.argsort(conf, kind="stable")
    n = len(conf)
    total = 0.0
    for part in np.array_split(order, min(n_bins, n)):
        total += len(part) * abs(conf[part].mean() - hit[part].mean())
    return float(total / n)


def _ci(stats: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # a resample can lack a class, so QWK is undefined
        lo, hi = np.nanquantile(stats, [a, 1 - a])
    return float(lo), float(hi)


def _group_stats(y, proba, cost) -> dict[str, float]:
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    return {
        "accuracy": float(np.mean(pred == y)), "within1": float(np.mean(np.abs(pred - y) <= 1)),
        "qwk": fast_qwk(y, pred), "big_errors": float(np.mean(np.abs(pred - y) >= 2)),
        "over": float(np.mean(pred > y)), "under": float(np.mean(pred < y)),
        "bias": float(np.mean(pred - y)), "ece": fast_ece(conf, (pred == y).astype(float)),
        "cost": float(np.mean(cost) * load_config("business")["per"]),
    }


def segment_report(y, proba, item_cost, segment, n_boot: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Per group: n and the metrics of the global model with percentile bootstrap intervals (``*_lo`` and ``*_hi``).

    ``proba`` are the calibrated out-of-fold probabilities and ``item_cost`` the realised cost of each property.
    Metrics: accuracy, within one rank, QWK, share with an error of two or more ranks, share over- and
    under-estimated, mean signed error (predicted minus true rank), ECE and cost per 1,000.
    """
    b = load_config("business")["bootstrap"]
    n_boot, seed = n_boot or b["n_resamples"], seed if seed is not None else b["seed"]
    y, proba, cost = np.asarray(y, dtype=int), np.asarray(proba, dtype=float), np.asarray(item_cost, dtype=float)
    seg = pd.Series(np.asarray(segment)).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = []
    for name in pd.unique(seg.dropna()):
        idx = np.flatnonzero((seg == name).to_numpy())
        point = _group_stats(y[idx], proba[idx], cost[idx])
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        boots = [_group_stats(y[idx][d], proba[idx][d], cost[idx][d]) for d in draws]
        row = {"segmento": name, "n": len(idx)}
        for k, v in point.items():
            lo, hi = _ci(np.array([bs[k] for bs in boots]), b["level"])
            row.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_diff(cost_alt, cost_base, n_boot: int | None = None, seed: int | None = None) -> dict[str, float]:
    """Mean per-property cost difference ``alt - base`` per 1,000 (negative = the alternative is cheaper).

    The interval resamples properties, so both costs are compared on the same rows. ``p_below_zero`` is the share of
    resamples with a negative difference.
    """
    cfg = load_config("business")
    b = cfg["bootstrap"]
    n_boot, seed = n_boot or b["n_resamples"], seed if seed is not None else b["seed"]
    d = np.asarray(cost_alt, dtype=float) - np.asarray(cost_base, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    stats = d[idx].mean(axis=1) * cfg["per"]
    lo, hi = _ci(stats, b["level"])
    return {"diff": float(d.mean() * cfg["per"]), "lo": lo, "hi": hi, "p_below_zero": float(np.mean(stats < 0))}


def decide_segmentation(overall: dict[str, float], by_group: pd.DataFrame) -> dict:
    """Rule fixed in advance: change the approach only if the whole interval of the overall paired cost difference
    is below zero AND no group clearly gets worse (its whole interval is above zero).

    ``by_group`` has columns ``segmento``, ``lo`` and ``hi`` (paired cost difference of the alternative per group).
    """
    worse = by_group.loc[by_group["lo"] > 0, "segmento"].tolist()
    overall_ok = overall["hi"] < 0
    return {"overall_interval_below_zero": bool(overall_ok), "groups_clearly_worse": worse,
            "change_approach": bool(overall_ok and not worse)}


def grouped_home_type(s: pd.Series) -> pd.Series:
    """Home type with the rare levels (fewer than ``min_category_count`` rows) grouped as ``otro``."""
    levels = [lv for lv, n in s.fillna("missing").astype(str).value_counts().items()
              if n >= load_config("model")["features"]["min_category_count"]]
    return s.where(s.isin(levels), "otro")


def error_segments(dev: pd.DataFrame, y, proba, item_cost, n_boot: int | None = None) -> pd.DataFrame:
    """Error report for the segments of the diagnosis: true range, year built (cut at 1970), home type, lot size,
    school rating and longitude (quartiles of the development set)."""
    classes = load_config("data")["class_order"]
    y = np.asarray(y, dtype=int)
    dev = dev.reset_index(drop=True)

    def quart(col, label):
        q = pd.qcut(dev[col], 4, duplicates="drop")
        names = {iv: f"{label} Q{i + 1} ({iv.left:,.4g} a {iv.right:,.4g})" for i, iv in enumerate(q.cat.categories)}
        return q.map(names).astype(str)

    defs = {
        "rango real": pd.Series([classes[i] for i in y]),
        "año de construcción": pd.Series(np.where(dev["yearBuilt"] < 1970, "antes de 1970", "1970 o después")),
        "tipo de inmueble": grouped_home_type(dev["homeType"]),
        "tamaño del lote": quart("lotSizeSqFt", "lote"),
        "calificación escolar": quart("avgSchoolRating", "escuela"),
        "longitud": quart("longitude", "longitud"),
    }
    out = [segment_report(y, proba, item_cost, seg, n_boot=n_boot).assign(dimension=dim) for dim, seg in defs.items()]
    res = pd.concat(out, ignore_index=True)
    # Within one true range the kappa is 0 by construction (one class has no variance), so it is not reported.
    res.loc[res.dimension == "rango real", ["qwk", "qwk_lo", "qwk_hi"]] = np.nan
    return res
