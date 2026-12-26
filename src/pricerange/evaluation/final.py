"""Metrics on the held-out test partition (the `evaluate` command). Reports only: it never writes the artifact."""

from __future__ import annotations

from pricerange.config import load_config
from pricerange.data import load_raw, make_partitions
from pricerange.evaluation.metrics import evaluate_predictions
from pricerange.predict import load_artifact


def evaluate_on_test(data_path=None, model_dir=None) -> dict:
    """Metrics of the saved model on the 10% test partition. The test set was already observed in iteration 1,
    so this number is a report, not a selection criterion. The metadata file is left untouched."""
    cfg = load_config("data")
    pipe, _meta = load_artifact(model_dir)
    _, test, _ = make_partitions(load_raw(data_path))
    y = test[cfg["target"]].map({c: i for i, c in enumerate(cfg["class_order"])}).to_numpy()
    return evaluate_predictions(y, pipe.predict_proba(test))
