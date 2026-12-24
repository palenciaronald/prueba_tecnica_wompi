"""Builds the final scikit-learn pipeline from ``config/selected_model.yaml``."""

from __future__ import annotations

import yaml
from sklearn.pipeline import Pipeline

from pricerange.config import CONFIG_DIR
from pricerange.features import FeatureBuilder
from pricerange.modeling.registry import catalog
from pricerange.modeling.tuning import factory_with


def load_selection() -> dict:
    with open(CONFIG_DIR / "selected_model.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_pipeline(selection: dict | None = None) -> Pipeline:
    """Feature builder + selected estimator. All learned state is fitted on whatever ``fit`` receives."""
    sel = selection or load_selection()
    cand = catalog()[sel["model"]]
    factory = factory_with(sel["model"], sel["params"]) if sel.get("params") else cand.factory
    return Pipeline([("features", FeatureBuilder(text=sel["text"])), ("model", factory())])
