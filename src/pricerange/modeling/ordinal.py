"""Ordinal estimators: Frank & Hall binary decomposition and rounded regression."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import KFold, cross_val_predict


class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    """Frank & Hall (2001): K-1 binary classifiers for P(y > k); class probabilities by differences."""

    def __init__(self, estimator, n_classes: int = 5):
        self.estimator = estimator
        self.n_classes = n_classes

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.arange(self.n_classes)
        self.models_ = [clone(self.estimator).fit(X, (y > k).astype(int)) for k in range(self.n_classes - 1)]
        return self

    def predict_proba(self, X):
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])  # P(y > k)
        gt = np.minimum.accumulate(np.clip(gt, 0, 1), axis=1)  # enforce monotone cumulative probabilities
        cum = np.hstack([np.ones((len(gt), 1)), gt, np.zeros((len(gt), 1))])
        p = np.clip(cum[:, :-1] - cum[:, 1:], 1e-9, None)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


class RoundedRegressor(BaseEstimator, ClassifierMixin):
    """Regress the rank, round to the nearest class. Probabilities: normal around the prediction.

    The spread is the std of out-of-fold residuals on the training data (inner K-fold), so it is
    not optimistic for flexible regressors.
    """

    def __init__(self, estimator, n_classes: int = 5, inner_folds: int = 3, seed: int = 42):
        self.estimator = estimator
        self.n_classes = n_classes
        self.inner_folds = inner_folds
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.classes_ = np.arange(self.n_classes)
        oof = cross_val_predict(
            clone(self.estimator), X, y, cv=KFold(self.inner_folds, shuffle=True, random_state=self.seed)
        )
        self.sigma_ = float(max(np.std(y - oof), 1e-3))
        self.model_ = clone(self.estimator).fit(X, y)
        return self

    def predict_value(self, X):
        return np.clip(self.model_.predict(X), 0, self.n_classes - 1)

    def predict_proba(self, X):
        mu = self.predict_value(X)[:, None]
        edges = np.arange(self.n_classes + 1) - 0.5
        edges[0], edges[-1] = -np.inf, np.inf
        cdf = norm.cdf((edges[None, :] - mu) / self.sigma_)
        p = np.clip(np.diff(cdf, axis=1), 1e-9, None)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.rint(self.predict_value(X)).astype(int)
