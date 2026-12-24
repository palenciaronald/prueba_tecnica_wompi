import numpy as np
import pytest

from pricerange.evaluation import calibration_table, confusion, evaluate_predictions, metrics_by_segment
from pricerange.evaluation.metrics import accuracy, mean_rank_error, qwk, rps, within_one


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3, 4, 2])
    proba = np.eye(5)[y]
    m = evaluate_predictions(y, proba)
    assert m["accuracy"] == 1 and m["within1"] == 1 and m["mean_rank_error"] == 0
    assert m["qwk"] == pytest.approx(1.0) and m["rps"] == pytest.approx(0.0)
    assert all(m[f"recall_{i}"] == 1 for i in range(5))


def test_distance_is_penalised_by_qwk_and_rank_error():
    y = np.array([0, 1, 2, 3, 4] * 4)
    off1 = np.clip(y + 1, 0, 4)
    off3 = np.where(y < 2, y + 3, y - 3)
    assert qwk(y, off1) > qwk(y, off3)
    assert mean_rank_error(y, off1) < mean_rank_error(y, off3)
    assert accuracy(y, off1) == pytest.approx(accuracy(y, off3), abs=0.21)
    assert within_one(y, off1) == 1.0 and within_one(y, off3) == 0.0


def test_known_values():
    y = np.array([0, 1, 2, 3])
    p = np.array([0, 1, 3, 3])
    assert accuracy(y, p) == 0.75
    assert mean_rank_error(y, p) == 0.25


def test_rps_prefers_closer_distribution():
    y = np.array([0])
    near = np.array([[0.2, 0.7, 0.1, 0.0, 0.0]])
    far = np.array([[0.0, 0.0, 0.1, 0.2, 0.7]])
    assert rps(y, near) < rps(y, far)


def test_recall_per_class_and_confusion():
    y = np.array([0, 0, 1, 1, 4])
    pred = np.array([0, 1, 1, 1, 3])
    proba = np.eye(5)[pred]
    m = evaluate_predictions(y, proba)
    assert m["recall_0"] == 0.5 and m["recall_1"] == 1.0 and m["recall_4"] == 0.0
    c = confusion(y, pred)
    assert c.sum() == 5 and c[0, 1] == 1 and c[4, 3] == 1


def test_calibration_table_and_segments():
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(5), 200)
    y = rng.integers(0, 5, 200)
    t = calibration_table(y, proba, n_bins=5)
    assert t.n.sum() == 200 and {"mean_confidence", "accuracy"} <= set(t.columns)
    seg = metrics_by_segment(y, proba.argmax(1), np.where(y > 2, "high", "low"))
    assert set(seg.segment) == {"high", "low"} and seg.n.sum() == 200
