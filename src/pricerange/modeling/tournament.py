"""Reproducible tournament: every candidate sees exactly the same folds."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricerange.config import load_config
from pricerange.evaluation.metrics import evaluate_predictions
from pricerange.features import FeatureBuilder
from pricerange.modeling.registry import Candidate, catalog, class_proba

METRICS = ["qwk", "accuracy", "within1", "mean_rank_error", "macro_f1", "rps", "log_loss", "ece"]


@dataclass
class FoldCache:
    """Features fitted on each training fold only (no information from the validation fold)."""

    data: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame]]

    @classmethod
    def build(cls, X: pd.DataFrame, folds, text_modes=("none", "svd"), groups=None, y=None, drop=None):
        """``y`` (ranks) is needed only when the groups include ``neighbors``."""
        data = {}
        y = None if y is None else np.asarray(y)
        for text in text_modes:
            for i, (tr, va) in enumerate(folds):
                fb = FeatureBuilder(text=text, groups=None if groups is None else tuple(groups), drop=drop)
                xtr = fb.fit_transform(X.iloc[tr], None if y is None else y[tr])
                data[(text, i)] = (xtr, fb.transform(X.iloc[va]))
        return cls(data)


def variants(candidates: dict[str, Candidate] | None = None, use_text: bool = True) -> list[tuple[Candidate, str]]:
    """Every candidate without text, plus the text variant of the models listed in ``tournament.text_models``."""
    candidates = candidates or catalog()
    text_models = set(load_config("model")["tournament"].get("text_models") or [])
    out = []
    for cand in candidates.values():
        out.append((cand, "none"))
        if use_text and not cand.baseline and (not text_models or cand.name in text_models):
            out.append((cand, "svd"))
    return out


def evaluate_variant(cand: Candidate, text: str, cache: FoldCache, y: np.ndarray, folds, factory=None):
    """Run one candidate across folds. Returns (per-fold metrics frame, out-of-fold probabilities)."""
    oof = np.zeros((len(y), 5))
    rows = []
    for i, (tr, va) in enumerate(folds):
        Xtr, Xva = cache.data[(text, i)]
        t0 = time.time()
        model = (factory or cand.factory)().fit(Xtr, y[tr])
        proba = class_proba(model, Xva)
        oof[va] = proba
        m = evaluate_predictions(y[va], proba)
        m.update(fold=i, fit_seconds=time.time() - t0)
        rows.append(m)
    return pd.DataFrame(rows), oof


def run_tournament(X: pd.DataFrame, y, folds, candidates=None, text_modes=None, verbose=True):
    """Return (summary, per_fold, oof). ``summary`` has mean and std per metric for each variant."""
    cfg = load_config("model")
    y = np.asarray(y)
    use_text = cfg["tournament"]["use_text_variants"]
    cache = FoldCache.build(X, folds, ("none", "svd") if use_text else ("none",), y=y)
    per_fold, oof, rows = [], {}, []
    for cand, text in variants(candidates, use_text):
        if text_modes and text not in text_modes:
            continue
        name = f"{cand.name}|{text}"
        f, p = evaluate_variant(cand, text, cache, y, folds)
        f.insert(0, "variant", name)
        per_fold.append(f)
        oof[name] = p
        row = {"variant": name, "model": cand.name, "text": text, "family": cand.family, "ordinal": cand.ordinal,
               "complexity": cand.complexity + (0.5 if text == "svd" else 0.0), "baseline": cand.baseline}
        for m in METRICS + [f"recall_{k}" for k in range(5)]:
            row[m] = f[m].mean()
            row[f"{m}_std"] = f[m].std(ddof=1)
        row["fit_seconds"] = f["fit_seconds"].mean()
        rows.append(row)
        if verbose:
            print(f"{name:40s} qwk={row['qwk']:.4f}±{row['qwk_std']:.4f} acc={row['accuracy']:.4f} "
                  f"±1={row['within1']:.4f} t={row['fit_seconds']:.1f}s", flush=True)
    summary = pd.DataFrame(rows).sort_values("qwk", ascending=False).reset_index(drop=True)
    return summary, pd.concat(per_fold, ignore_index=True), oof


def select_finalists(summary: pd.DataFrame, cost_col: str = "cost_per_1000") -> tuple[pd.DataFrame, float]:
    """FR-106: among the non-baseline variants whose QWK is at least ``best - qwk_margin``, the ``finalists`` with
    the lowest cost. Returns (finalists, qwk threshold). Uses cross-validation results only."""
    cfg = load_config("model")["selection"]
    s = summary[~summary.baseline]
    threshold = float(s.qwk.max() - cfg["qwk_margin"])
    eligible = s[s.qwk >= threshold].sort_values([cost_col, "qwk"], ascending=[True, False])
    return eligible.head(cfg["finalists"]).reset_index(drop=True), threshold


def business_metrics(y, oof: np.ndarray, folds, biz: dict | None = None) -> dict:
    """Business cost of a variant from its out-of-fold probabilities (FR-101, FR-102).

    The probabilities are calibrated with a temperature learned on the other folds (see ``calibration``), the
    cost rule is applied inside each validation fold with the review capacity of ``config/business.yaml``, and
    costs are reported per 1,000 properties. ``item_cost`` has the realised cost of every property (dev order).
    """
    from pricerange.decision.cost import cost_per_1000, item_costs, review_flags_cost
    from pricerange.evaluation.metrics import expected_calibration_error
    from pricerange.modeling.calibration import crossfit_calibration

    biz = biz or load_config("business")
    y = np.asarray(y, dtype=int)
    cal, temps = crossfit_calibration(oof, y, folds)
    pred = oof.argmax(axis=1)
    item = np.zeros(len(y))
    fold_cost, fold_cost_raw, fold_cost_none = [], [], []
    for _, va in folds:
        flags = review_flags_cost(cal[va], biz)
        item[va] = item_costs(y[va], pred[va], flags, biz)
        fold_cost.append(cost_per_1000(y[va], pred[va], flags, biz))
        fold_cost_raw.append(cost_per_1000(y[va], pred[va], review_flags_cost(oof[va], biz), biz))
        fold_cost_none.append(cost_per_1000(y[va], pred[va], np.zeros(len(va), dtype=bool), biz))
    return {
        "cost_per_1000": float(np.mean(fold_cost)), "cost_per_1000_std": float(np.std(fold_cost, ddof=1)),
        "cost_raw_per_1000": float(np.mean(fold_cost_raw)), "cost_no_review_per_1000": float(np.mean(fold_cost_none)),
        "ece_raw": expected_calibration_error(y, oof), "ece_calibrated": expected_calibration_error(y, cal),
        "temperature": float(np.mean(temps)), "fold_cost": fold_cost, "item_cost": item,
    }
