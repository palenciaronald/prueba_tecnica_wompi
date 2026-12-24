"""Hyperparameter search (Optuna) and feature-group ablation, on the tournament folds."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pricerange.config import load_config
from pricerange.features import FeatureBuilder
from pricerange.modeling.ordinal import OrdinalClassifier, RoundedRegressor
from pricerange.modeling.registry import SEED, Candidate, _cat, _lgbm, _lgbm_reg, _logreg, _xgb
from pricerange.modeling.tournament import FoldCache, evaluate_variant

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _space(name: str, t: optuna.Trial) -> dict:
    if name.startswith("lgbm"):
        return dict(
            n_estimators=t.suggest_int("n_estimators", 150, 600),
            learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
            num_leaves=t.suggest_int("num_leaves", 8, 64),
            min_child_samples=t.suggest_int("min_child_samples", 10, 60),
            subsample=t.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
    if name.startswith("xgb"):
        return dict(
            n_estimators=t.suggest_int("n_estimators", 150, 600),
            learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
            max_depth=t.suggest_int("max_depth", 3, 8),
            min_child_weight=t.suggest_int("min_child_weight", 1, 10),
            subsample=t.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
    if name.startswith("catboost"):
        return dict(
            iterations=t.suggest_int("iterations", 200, 600),
            depth=t.suggest_int("depth", 4, 8),
            learning_rate=t.suggest_float("learning_rate", 0.03, 0.15, log=True),
            l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 10.0),
        )
    if name in ("rf_multinomial", "extratrees_multinomial"):
        return dict(
            n_estimators=t.suggest_int("n_estimators", 300, 800),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 5),
            max_features=t.suggest_float("max_features", 0.2, 0.8),
        )
    if name.startswith("logreg"):
        return dict(C=t.suggest_float("C", 1e-3, 10.0, log=True))
    if name == "ridge_rounded":
        return dict(alpha=t.suggest_float("alpha", 0.1, 1000.0, log=True))
    raise KeyError(name)


def factory_with(name: str, p: dict) -> Callable[[], object]:
    """Estimator factory for candidate ``name`` with hyperparameters ``p``."""
    if name == "lgbm_multinomial":
        return lambda: _lgbm(**p)
    if name == "lgbm_ordinal":
        return lambda: OrdinalClassifier(_lgbm(**p))
    if name == "lgbm_rounded":
        return lambda: RoundedRegressor(_lgbm_reg(**p))
    if name == "xgb_multinomial":
        return lambda: _xgb(**p)
    if name == "xgb_ordinal":
        return lambda: OrdinalClassifier(_xgb(**p))
    if name == "catboost_multinomial":
        return lambda: _cat(**p)
    if name == "catboost_ordinal":
        return lambda: OrdinalClassifier(_cat(**p))
    if name == "rf_multinomial":
        return lambda: RandomForestClassifier(min_samples_split=2, n_jobs=4, random_state=SEED, **p)
    if name == "extratrees_multinomial":
        return lambda: ExtraTreesClassifier(n_jobs=4, random_state=SEED, **p)
    if name == "logreg_multinomial":
        return lambda: _logreg(**p)
    if name == "logreg_ordinal":
        return lambda: OrdinalClassifier(_logreg(**p))
    if name == "ridge_rounded":
        return lambda: RoundedRegressor(make_pipeline(StandardScaler(), Ridge(**p)))
    raise KeyError(name)


def tune_variant(cand: Candidate, text: str, cache: FoldCache, y, folds, n_trials=None, timeout=None):
    """Maximise mean CV QWK. Returns (best_params, best_value, trials frame, seconds)."""
    cfg = load_config("model")["optuna"]
    n_trials = n_trials or cfg["n_trials"]
    timeout = timeout or cfg["timeout_seconds"]
    y = np.asarray(y)

    def objective(trial: optuna.Trial) -> float:
        params = _space(cand.name, trial)
        res, _ = evaluate_variant(cand, text, cache, y, folds, factory=factory_with(cand.name, params))
        return float(res["qwk"].mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study.best_params, float(study.best_value), study.trials_dataframe(), time.time() - t0


def ablate_groups(X: pd.DataFrame, y, folds, cand: Candidate, text: str, factory=None) -> pd.DataFrame:
    """Drop one feature group at a time (and the text block) and report the change in mean CV QWK."""
    y = np.asarray(y)
    rows = []
    base_cache = FoldCache.build(X, folds, (text,))
    base, _ = evaluate_variant(cand, text, base_cache, y, folds, factory=factory)
    rows.append({"configuration": "all groups", "qwk": base.qwk.mean(), "qwk_std": base.qwk.std(ddof=1)})
    for g in FeatureBuilder.ALL_GROUPS:
        groups = tuple(x for x in FeatureBuilder.ALL_GROUPS if x != g)
        cache = FoldCache.build(X, folds, (text,), groups=groups)
        res, _ = evaluate_variant(cand, text, cache, y, folds, factory=factory)
        rows.append({"configuration": f"without {g}", "qwk": res.qwk.mean(), "qwk_std": res.qwk.std(ddof=1)})
    if text == "svd":
        cache = FoldCache.build(X, folds, ("none",))
        res, _ = evaluate_variant(cand, "none", cache, y, folds, factory=factory)
        rows.append({"configuration": "without text", "qwk": res.qwk.mean(), "qwk_std": res.qwk.std(ddof=1)})
    out = pd.DataFrame(rows)
    out["delta_vs_all"] = out.qwk - out.qwk.iloc[0]
    return out
