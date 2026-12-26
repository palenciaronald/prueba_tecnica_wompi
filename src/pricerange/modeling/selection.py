"""Evaluation of a full selection (variant + parameters) with the production pipeline, and selection rule helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from sklearn.base import clone

from pricerange.config import CONFIG_DIR, load_config
from pricerange.evaluation.metrics import evaluate_predictions
from pricerange.modeling.pipeline import build_pipeline
from pricerange.modeling.tournament import business_metrics


def selection_dict(variant: str, params: dict | None = None) -> dict:
    """``variant`` is ``"<model>|<text>"`` as in the tournament; ``params`` override the library defaults."""
    model, text = variant.split("|")
    return {"variant": variant, "model": model, "text": text, "params": dict(params or {})}


def cv_selection(sel: dict, frame, y, folds) -> dict:
    """Out-of-fold probabilities, technical metrics and business cost of ``sel`` (the exact production pipeline)."""
    y = np.asarray(y)
    oof = np.zeros((len(frame), 5))
    for tr, va in folds:
        oof[va] = clone(build_pipeline(sel)).fit(frame.iloc[tr], y[tr]).predict_proba(frame.iloc[va])
    bm = business_metrics(y, oof, folds)
    return {"oof": oof, "metrics": evaluate_predictions(y, oof), "business": bm}


def write_selected(sel: dict, extra: dict | None = None, path: Path | None = None) -> Path:
    """Write ``config/selected_model.yaml``: the model that ``train`` builds. Parameters live here, not in code."""
    path = path or CONFIG_DIR / "selected_model.yaml"
    body = {**sel, **(extra or {})}
    header = "# Written by notebooks/06_optimizacion.ipynb. Empty params: library defaults of config/model.yaml.\n"
    path.write_text(header + yaml.safe_dump(body, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def reserve_eval(sel: dict, search, y_search, reserve, y_reserve, folds_search) -> dict:
    """Fit ``sel`` on the search set and measure cost and metrics on the reserve (rows the search never saw).

    The temperature is learned on out-of-fold predictions of the search set, so nothing from the reserve leaks into
    the calibration. Returns the realised cost of every reserve property, so two selections can be compared pairwise.
    """
    from pricerange.decision.cost import item_costs, review_flags_cost
    from pricerange.modeling.calibration import apply_temperature, fit_temperature

    y_search, y_reserve = np.asarray(y_search), np.asarray(y_reserve)
    oof = cv_selection(sel, search, y_search, folds_search)["oof"]
    temperature = fit_temperature(oof, y_search)
    pipe = build_pipeline(sel).fit(search, y_search)
    proba = apply_temperature(pipe.predict_proba(reserve), temperature)
    flags = review_flags_cost(proba)
    item = item_costs(y_reserve, proba.argmax(axis=1), flags)
    return {"item_cost": item, "cost_per_1000": float(item.mean() * load_config("business")["per"]),
            "metrics": evaluate_predictions(y_reserve, proba), "temperature": temperature,
            "reviewed": float(flags.mean())}
