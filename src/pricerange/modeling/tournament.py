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
    candidates = candidates or catalog()
    out = []
    for cand in candidates.values():
        out.append((cand, "none"))
        if use_text and not cand.baseline:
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


def select_model(summary: pd.DataFrame, exclude_baselines: bool = True) -> tuple[str, pd.DataFrame]:
    """Selection rule: best mean QWK; among variants within 1 std of the best, the simplest;
    ties by mean rank error and then RPS. Returns (variant, short-list)."""
    cfg = load_config("model")["selection"]
    s = summary[~summary.baseline] if exclude_baselines else summary
    best = s.loc[s.qwk.idxmax()]
    k = cfg["simplicity_within_std"]
    short = s[s.qwk >= best.qwk - k * best.qwk_std].copy()
    short = short.sort_values(["complexity", "mean_rank_error", "rps"], ascending=[True, True, True])
    return short.iloc[0]["variant"], short
