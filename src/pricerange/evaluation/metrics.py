"""Evaluation metrics for ordinal classification (FR-007)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score


def _arr(a) -> np.ndarray:
    return np.asarray(a)


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(_arr(y_true) == _arr(y_pred)))


def within_one(y_true, y_pred) -> float:
    return float(np.mean(np.abs(_arr(y_true) - _arr(y_pred)) <= 1))


def mean_rank_error(y_true, y_pred) -> float:
    return float(np.mean(np.abs(_arr(y_true) - _arr(y_pred))))


def qwk(y_true, y_pred) -> float:
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def recall_per_class(y_true, y_pred, n_classes: int = 5) -> np.ndarray:
    return recall_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)


def rps(y_true, proba) -> float:
    """Ranked probability score (lower is better): mean squared gap between cumulative distributions."""
    proba = _arr(proba)
    k = proba.shape[1]
    onehot = np.eye(k)[_arr(y_true).astype(int)]
    gap = np.cumsum(proba, axis=1) - np.cumsum(onehot, axis=1)
    return float(np.mean(np.sum(gap[:, :-1] ** 2, axis=1) / (k - 1)))


def log_loss_safe(y_true, proba, eps: float = 1e-12) -> float:
    proba = np.clip(_arr(proba), eps, 1)
    return float(-np.mean(np.log(proba[np.arange(len(proba)), _arr(y_true).astype(int)])))


def calibration_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Reliability of the confidence (max probability): mean confidence vs. accuracy per bin."""
    proba = _arr(proba)
    conf = proba.max(axis=1)
    hit = (proba.argmax(axis=1) == _arr(y_true)).astype(float)
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bins = pd.cut(conf, np.unique(edges), labels=False)
    df = pd.DataFrame({"bin": bins, "conf": conf, "hit": hit})
    out = df.groupby("bin").agg(n=("hit", "size"), mean_confidence=("conf", "mean"), accuracy=("hit", "mean"))
    return out.reset_index(drop=True)


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    t = calibration_table(y_true, proba, n_bins)
    return float(np.sum(t.n * (t.mean_confidence - t.accuracy).abs()) / t.n.sum())


def evaluate_predictions(y_true, proba) -> dict:
    """All metrics from true ranks (0..4) and a probability matrix."""
    proba = _arr(proba)
    y_true = _arr(y_true).astype(int)
    pred = proba.argmax(axis=1)
    rec = recall_per_class(y_true, pred, proba.shape[1])
    out = {
        "accuracy": accuracy(y_true, pred),
        "within1": within_one(y_true, pred),
        "mean_rank_error": mean_rank_error(y_true, pred),
        "qwk": qwk(y_true, pred),
        "macro_f1": macro_f1(y_true, pred),
        "rps": rps(y_true, proba),
        "log_loss": log_loss_safe(y_true, proba),
        "ece": expected_calibration_error(y_true, proba),
    }
    out.update({f"recall_{i}": float(r) for i, r in enumerate(rec)})
    return out


def metrics_by_segment(y_true, pred, segment) -> pd.DataFrame:
    """Accuracy, within-one, QWK and rank error for each value of ``segment``."""
    df = pd.DataFrame({"y": _arr(y_true), "p": _arr(pred), "s": _arr(segment)})
    rows = []
    for name, g in df.groupby("s", observed=True):
        rows.append(
            {
                "segment": name,
                "n": len(g),
                "accuracy": accuracy(g.y, g.p),
                "within1": within_one(g.y, g.p),
                "mean_rank_error": mean_rank_error(g.y, g.p),
                "qwk": qwk(g.y, g.p) if g.y.nunique() > 1 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def confusion(y_true, y_pred, n_classes: int = 5) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(_arr(y_true).astype(int), _arr(y_pred).astype(int), strict=True):
        m[t, p] += 1
    return m
