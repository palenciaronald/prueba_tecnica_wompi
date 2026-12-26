"""Temperature scaling of class probabilities, learned on out-of-fold predictions only."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import BaseEstimator, ClassifierMixin

_EPS = 1e-12


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """``p ** (1 / T)`` renormalised. T > 1 softens the probabilities, T < 1 sharpens them, T = 1 leaves them."""
    p = np.clip(np.asarray(proba, dtype=float), _EPS, 1.0) ** (1.0 / temperature)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y, bounds: tuple[float, float] = (0.2, 5.0)) -> float:
    """Temperature that minimises the log loss of ``proba`` against the true ranks ``y``."""
    y = np.asarray(y, dtype=int)

    def loss(t: float) -> float:
        p = apply_temperature(proba, t)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], _EPS, 1.0))))

    return float(minimize_scalar(loss, bounds=bounds, method="bounded").x)


def crossfit_calibration(oof: np.ndarray, y, folds) -> tuple[np.ndarray, list[float]]:
    """Calibrate each fold with a temperature learned on the OTHER folds' out-of-fold predictions.

    The fold being calibrated never contributes to its own temperature, so the result is an honest estimate of
    what calibration does to new data.
    """
    y = np.asarray(y, dtype=int)
    out = np.zeros_like(oof, dtype=float)
    temps = []
    for _, va in folds:
        rest = np.setdiff1d(np.arange(len(y)), va)
        t = fit_temperature(oof[rest], y[rest])
        out[va] = apply_temperature(oof[va], t)
        temps.append(t)
    return out, temps


class TemperatureCalibrated(BaseEstimator, ClassifierMixin):
    """A fitted pipeline plus a temperature: ``predict_proba`` returns calibrated probabilities."""

    def __init__(self, pipeline, temperature: float = 1.0):
        self.pipeline = pipeline
        self.temperature = temperature

    @property
    def classes_(self):
        return self.pipeline.classes_

    def predict_proba(self, X):
        return apply_temperature(self.pipeline.predict_proba(X), self.temperature)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
