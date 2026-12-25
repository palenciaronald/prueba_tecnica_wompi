"""Metrics on the held-out test partition (the `evaluate` command)."""

from __future__ import annotations

import json

from pricerange.config import load_config
from pricerange.data import load_raw, make_partitions
from pricerange.evaluation.metrics import evaluate_predictions
from pricerange.modeling.train import artifact_paths
from pricerange.predict import load_artifact


def evaluate_on_test(data_path=None, model_dir=None) -> dict:
    cfg = load_config("data")
    pipe, meta = load_artifact(model_dir)
    _, test, _ = make_partitions(load_raw(data_path))
    y = test[cfg["target"]].map({c: i for i, c in enumerate(cfg["class_order"])}).to_numpy()
    metrics = evaluate_predictions(y, pipe.predict_proba(test))
    meta["test_metrics"] = metrics
    _, meta_path = artifact_paths(model_dir)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return metrics
