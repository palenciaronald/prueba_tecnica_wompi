"""Cost of a review policy, with cases computed by hand (config/business.yaml defaults)."""

import numpy as np
import pytest

from pricerange.decision.cost import (
    bootstrap_ci,
    cost_matrix,
    cost_per_1000,
    expected_accept_cost,
    item_costs,
    review_flags_cost,
    value_breakdown,
)

CFG = {
    "review_cost": 1.0, "review_accuracy": 1.0, "error_cost_by_distance": [0, 2, 8, 8, 8], "error_cost_matrix": None,
    "review_capacity": 0.5, "per": 1000, "bootstrap": {"n_resamples": 200, "seed": 1, "level": 0.95},
}


def test_matrix_symmetric_by_distance():
    m = cost_matrix(CFG)
    assert m[0, 0] == 0 and m[0, 1] == 2 and m[1, 0] == 2 and m[0, 2] == 8 and m[4, 0] == 8
    assert (m == m.T).all()


def test_matrix_can_be_asymmetric():
    cfg = {**CFG, "error_cost_matrix": (np.ones((5, 5)) - np.eye(5)).tolist()}
    cfg["error_cost_matrix"][0][1] = 10  # true 0 predicted 1 costs more than the reverse
    m = cost_matrix(cfg)
    assert m[0, 1] == 10 and m[1, 0] == 1


def test_expected_cost_by_hand():
    p = np.array([[0, 0, 1, 0, 0], [0.5, 0.5, 0, 0, 0], [0, 0.5, 0, 0.5, 0.0]])
    # row 0: sure -> 0. row 1: pred 0 (first max): 0.5*0 + 0.5*2 = 1. row 2: pred 1: 0.5*0 + 0.5*8 = 4
    assert expected_accept_cost(p, cfg=CFG) == pytest.approx([0.0, 1.0, 4.0])


def test_review_only_when_expected_cost_exceeds_review_cost():
    p = np.array([[0, 0, 1, 0, 0], [0.5, 0.5, 0, 0, 0], [0, 0.5, 0, 0.5, 0.0]])
    # capacity 100%: row 1 has expected cost exactly 1 (not greater), so only row 2 is reviewed
    assert review_flags_cost(p, CFG, capacity=1.0).tolist() == [False, False, True]


def test_capacity_keeps_highest_expected_cost():
    p = np.array([[0, 0.5, 0, 0.5, 0], [0, 0.4, 0, 0.6, 0], [0, 0.1, 0.0, 0.9, 0], [0, 0.45, 0, 0.55, 0]])
    # predictions 1, 3, 3, 3: expected costs 0.5*8, 0.4*8, 0.1*8, 0.45*8 = 4.0, 3.2, 0.8, 3.6
    assert expected_accept_cost(p, cfg=CFG) == pytest.approx([4.0, 3.2, 0.8, 3.6])
    flags = review_flags_cost(p, CFG, capacity=0.5)  # budget 2 of 4: the two largest (4.0 and 3.6)
    assert flags.tolist() == [True, False, False, True]


def test_realised_cost_by_hand():
    y, pred = [0, 1, 2], [0, 0, 0]
    flags = [False, False, True]
    # row 0 correct: 0; row 1 off by 1: 2; row 2 reviewed: 1 -> total 3 -> per 1000 = 1000
    assert item_costs(y, pred, flags, CFG).tolist() == [0.0, 2.0, 1.0]
    assert cost_per_1000(y, pred, flags, CFG) == pytest.approx(1000.0)
    assert cost_per_1000(y, pred, [True] * 3, CFG) == pytest.approx(1000.0)  # review everything = 1 each
    assert cost_per_1000(y, pred, [False] * 3, CFG) == pytest.approx((0 + 2 + 8) / 3 * 1000)


def test_extra_review_costs_review_cost():
    y, pred = [1, 1], [0, 0]
    assert item_costs(y, pred, [False, False], CFG, extra_review=[True, False]).tolist() == [1.0, 2.0]


def test_bootstrap_interval_contains_mean():
    v = np.random.default_rng(0).normal(1.0, 0.5, 500)
    lo, hi = bootstrap_ci(v, CFG)
    assert lo < v.mean() * 1000 < hi


def test_value_breakdown_by_hand():
    import pandas as pd

    pol = pd.DataFrame({"politica": ["revisar al azar", "regla"], "revisados": [0.3, 0.3], "costo_por_1000": [1004.0, 830.0]})
    cfg = {**CFG, "money_example": {"review_cost_cop": 20000, "batch_size": 1000, "batches_per_year": 52}}
    out = value_breakdown(pol, cfg)
    assert out["costo de revisar"].tolist() == pytest.approx([300, 300])
    assert out["costo de equivocarse"].tolist() == pytest.approx([704, 530])
    assert out["ahorro vs. revisar al azar"].tolist() == pytest.approx([0, 174])
    assert out["ahorro al año (millones COP, ilustrativo)"].iloc[1] == pytest.approx(180.96)
