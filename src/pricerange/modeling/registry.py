"""Candidate models of the tournament. Every factory returns an estimator over feature frames."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pricerange.config import load_config
from pricerange.modeling.ordinal import OrdinalClassifier, RoundedRegressor

SEED = load_config("data")["seed"]


def _defaults(name: str) -> dict:
    """Library defaults from ``config/model.yaml`` (a fresh copy)."""
    return dict(load_config("model")["defaults"][name])


class ColumnSubset(BaseEstimator, ClassifierMixin):
    """Select columns (by name) and delegate to an inner classifier; used for location-only baselines."""

    def __init__(self, columns: tuple[str, ...], estimator):
        self.columns = columns
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.base import clone

        self.model_ = clone(self.estimator).fit(X[list(self.columns)], y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X[list(self.columns)])

    def predict(self, X):
        return self.model_.predict(X[list(self.columns)])


def _lgbm(**kw):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**{**_defaults("lgbm"), "random_state": SEED, **kw})


def _lgbm_reg(**kw):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(**{**_defaults("lgbm"), "random_state": SEED, **kw})


def _xgb(**kw):
    from xgboost import XGBClassifier

    return XGBClassifier(**{**_defaults("xgb"), "random_state": SEED, **kw})


def _cat(**kw):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(**{**_defaults("catboost"), "random_seed": SEED, **kw})


def _logreg(**kw):
    return make_pipeline(StandardScaler(), LogisticRegression(**{**_defaults("logreg"), **kw}))


def _rf(**kw):
    return RandomForestClassifier(**{**_defaults("random_forest"), "random_state": SEED, **kw})


def _et(**kw):
    return ExtraTreesClassifier(**{**_defaults("extra_trees"), "random_state": SEED, **kw})


def _ridge(**kw):
    return make_pipeline(StandardScaler(), Ridge(**{**_defaults("ridge"), **kw}))


def _knn(**kw):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(**{**_defaults("knn_location"), **kw}))


@dataclass(frozen=True)
class Candidate:
    name: str
    factory: Callable[..., object]
    complexity: float          # used for the "simplest within 1 std" rule
    family: str
    ordinal: str = "none"      # none | frank_hall | rounded
    params: dict = field(default_factory=dict)
    baseline: bool = False


def catalog() -> dict[str, Candidate]:
    c: dict[str, Candidate] = {}

    def add(*args, **kw):
        cand = Candidate(*args, **kw)
        c[cand.name] = cand

    add("baseline_majority", lambda: DummyClassifier(strategy="prior"), 0.0, "baseline", baseline=True)
    add("baseline_knn_location",
        lambda: ColumnSubset(("latitude", "longitude"), _knn()),
        0.5, "baseline", baseline=True)
    add("logreg_multinomial", _logreg, 1.0, "linear")
    add("logreg_ordinal", lambda: OrdinalClassifier(_logreg()), 1.5, "linear", "frank_hall")
    add("ridge_rounded", lambda: RoundedRegressor(_ridge()), 1.0, "linear",
        "rounded")
    add("rf_multinomial", _rf, 3.0,
        "tree")
    add("extratrees_multinomial", _et,
        3.0, "tree")
    add("lgbm_multinomial", _lgbm, 4.0, "boosting")
    add("lgbm_ordinal", lambda: OrdinalClassifier(_lgbm()), 4.5, "boosting", "frank_hall")
    add("lgbm_rounded", lambda: RoundedRegressor(_lgbm_reg()), 4.0, "boosting", "rounded")
    add("xgb_multinomial", _xgb, 4.0, "boosting")
    add("xgb_ordinal", lambda: OrdinalClassifier(_xgb()), 4.5, "boosting", "frank_hall")
    add("catboost_multinomial", _cat, 5.0, "boosting")
    add("catboost_ordinal", lambda: OrdinalClassifier(_cat()), 5.5, "boosting", "frank_hall")
    return c


def class_proba(model, X: pd.DataFrame, n_classes: int = 5) -> np.ndarray:
    """Probability matrix with one column per class even if the model saw fewer classes."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), n_classes))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out
