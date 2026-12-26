"""One model or several: global, global with the group as a variable, and one model per group.

All fitting happens on the training rows of each fold, including the clustering. Nothing here reads the test or the
simulated production partitions: callers pass the development frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split

from pricerange.decision.cost import item_costs, review_flags_cost
from pricerange.evaluation.metrics import evaluate_predictions
from pricerange.modeling.pipeline import build_pipeline
from pricerange.modeling.tournament import business_metrics
from pricerange.segmentation.clustering import SegmentationModel, align_labels, order_labels

N_CLASSES = 5


def _thresholds_supported(y: np.ndarray, min_rows: int) -> bool:
    """Every binary threshold of the ordinal model (y > k) has at least ``min_rows`` rows on each side."""
    return all((y > k).sum() >= min_rows and (y <= k).sum() >= min_rows for k in range(N_CLASSES - 1))


class SegmentedModel(BaseEstimator, ClassifierMixin):
    """``mode="feature"``: one model with the group as extra variables. ``mode="per_group"``: one model per group.

    A group too small to support every ordinal threshold (``min_rows`` per side) is scored by the global model
    (``fallback_groups_`` lists them). The clustering is fitted in ``fit`` on whatever rows it receives.
    """

    def __init__(self, base, n_clusters: int, use_geo: bool = True, mode: str = "feature", min_rows: int = 15,
                 seed: int = 42):
        self.base = base
        self.n_clusters = n_clusters
        self.use_geo = use_geo
        self.mode = mode
        self.min_rows = min_rows
        self.seed = seed

    def _onehot(self, labels: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(np.eye(self.n_clusters)[labels], columns=[f"segment_{g}" for g in range(self.n_clusters)])

    def fit(self, X: pd.DataFrame, y) -> SegmentedModel:
        y = np.asarray(y, dtype=int)
        self.classes_ = np.arange(N_CLASSES)
        self.seg_ = SegmentationModel(self.n_clusters, self.use_geo, self.seed).fit(X)
        labels = self.seg_.predict(X)
        if self.mode == "feature":
            self.features_ = clone(self.base[0])
            F = self.features_.fit_transform(X, y)
            F = pd.concat([F.reset_index(drop=True), self._onehot(labels)], axis=1)
            self.model_ = clone(self.base[-1]).fit(F, y)
        else:
            self.global_ = clone(self.base).fit(X, y)
            self.group_models_, self.fallback_groups_ = {}, []
            for g in range(self.n_clusters):
                m = labels == g
                if _thresholds_supported(y[m], self.min_rows):
                    self.group_models_[g] = clone(self.base).fit(X[m], y[m])
                else:
                    self.fallback_groups_.append(g)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        labels = self.seg_.predict(X)
        if self.mode == "feature":
            F = pd.concat([self.features_.transform(X).reset_index(drop=True), self._onehot(labels)], axis=1)
            return self.model_.predict_proba(F)
        out = self.global_.predict_proba(X)
        for g, model in self.group_models_.items():
            m = labels == g
            if m.any():
                out[m] = model.predict_proba(X[m])
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def cv_alternatives(sel: dict, dev: pd.DataFrame, y, folds, n_clusters: int, use_geo: bool = True, seed: int = 42,
                    min_rows: int = 15, order_by: str = "avgSchoolRating") -> dict:
    """Out-of-fold probabilities of the three approaches with the clustering fitted inside each training fold.

    Returns ``oof`` (raw probabilities by approach), ``business`` (``business_metrics`` by approach, with the realised
    cost of every property), ``labels`` (group of each validation row, with the labels of every fold matched to
    those of fold 0 through the unlabelled predictors only), ``fold_ari`` (agreement between the clusterings of
    different folds on all development rows) and ``fallback`` (groups scored by the global model, per fold).
    """
    from sklearn.metrics import adjusted_rand_score

    y = np.asarray(y, dtype=int)
    dev = dev.reset_index(drop=True)
    base = build_pipeline(sel)
    names = ("global", "feature", "per_group")
    oof = {n: np.zeros((len(dev), N_CLASSES)) for n in names}
    labels = np.zeros(len(dev), dtype=int)
    fold_labels_all, fallback, ref = [], [], None
    for tr, va in folds:
        oof["global"][va] = clone(base).fit(dev.iloc[tr], y[tr]).predict_proba(dev.iloc[va])
        feat = SegmentedModel(base, n_clusters, use_geo, "feature", min_rows, seed).fit(dev.iloc[tr], y[tr])
        oof["feature"][va] = feat.predict_proba(dev.iloc[va])
        pg = SegmentedModel(base, n_clusters, use_geo, "per_group", min_rows, seed).fit(dev.iloc[tr], y[tr])
        oof["per_group"][va] = pg.predict_proba(dev.iloc[va])
        fallback.append(list(pg.fallback_groups_))
        all_lab = pg.seg_.predict(dev)
        if ref is None:
            ref = all_lab
        perm = align_labels(ref, all_lab, n_clusters)
        fold_labels_all.append(perm[all_lab])
        labels[va] = perm[all_lab[va]]
    # Readable ids: group 0 has the lowest median school rating (reference clustering of fold 0).
    relabel = order_labels(dev, ref, order_by)
    to_new = {int(o): int(n) for o, n in zip(ref, relabel, strict=True)}
    labels = np.array([to_new[g] for g in labels])
    pairs = [adjusted_rand_score(fold_labels_all[i], fold_labels_all[j])
             for i in range(len(folds)) for j in range(i + 1, len(folds))]
    return {
        "oof": oof, "labels": labels, "fold_ari": float(np.mean(pairs)), "fallback": fallback,
        "business": {n: business_metrics(y, oof[n], folds) for n in names},
    }


def fold_fit_diagnostics(sel: dict, dev: pd.DataFrame, y, folds) -> tuple[pd.DataFrame, np.ndarray]:
    """Train and validation metrics of each fold (raw probabilities, same review rule), plus the out-of-fold matrix.

    The cost uses the raw probabilities in both cases, so it is comparable between train and validation but not with
    the calibrated cost of the tournament.
    """
    y = np.asarray(y, dtype=int)
    dev = dev.reset_index(drop=True)
    oof = np.zeros((len(dev), N_CLASSES))
    rows = []
    for i, (tr, va) in enumerate(folds):
        model = clone(build_pipeline(sel)).fit(dev.iloc[tr], y[tr])
        oof[va] = model.predict_proba(dev.iloc[va])
        for part, idx in (("entrenamiento", tr), ("validación", va)):
            p = oof[va] if part == "validación" else model.predict_proba(dev.iloc[idx])
            m = evaluate_predictions(y[idx], p)
            flags = review_flags_cost(p)
            cost = item_costs(y[idx], p.argmax(axis=1), flags).mean() * 1000
            rows.append({"fold": i, "parte": part, "n": len(idx), "accuracy": m["accuracy"], "within1": m["within1"],
                         "qwk": m["qwk"], "log_loss": m["log_loss"], "cost_raw": float(cost)})
    return pd.DataFrame(rows), oof


def learning_curve(sel: dict, dev: pd.DataFrame, y, folds, fractions=(0.25, 0.5, 0.75, 1.0), seed: int = 42,
                   full_oof: np.ndarray | None = None) -> pd.DataFrame:
    """Cost and metrics when each fold trains on a stratified fraction of its training rows (validation unchanged).

    The cost is computed as in the tournament (calibration cross-fitted, rule applied inside each fold). With
    ``full_oof`` the fraction 1.0 reuses those predictions instead of refitting.
    """
    y = np.asarray(y, dtype=int)
    dev = dev.reset_index(drop=True)
    rows = []
    for frac in fractions:
        if frac >= 1.0 and full_oof is not None:
            oof, n_tr = full_oof, int(np.mean([len(tr) for tr, _ in folds]))
        else:
            oof = np.zeros((len(dev), N_CLASSES))
            sizes = []
            for tr, va in folds:
                sub = tr if frac >= 1.0 else train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)[0]
                sizes.append(len(sub))
                oof[va] = clone(build_pipeline(sel)).fit(dev.iloc[sub], y[sub]).predict_proba(dev.iloc[va])
            n_tr = int(np.mean(sizes))
        bm = business_metrics(y, oof, folds)
        m = evaluate_predictions(y, oof)
        rows.append({"fraccion": frac, "n_entrenamiento": n_tr, "costo_por_1000": bm["cost_per_1000"],
                     "costo_std_folds": bm["cost_per_1000_std"], "qwk": m["qwk"], "accuracy": m["accuracy"]})
    return pd.DataFrame(rows)
