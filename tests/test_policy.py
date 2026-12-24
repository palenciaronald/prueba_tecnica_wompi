import numpy as np

from pricerange.decision import review_flags

CFG = {"review_capacity": 0.3, "always_review_classes": [], "confidence_threshold": None}


def test_capacity_and_lowest_confidence_first():
    conf = np.linspace(0.3, 0.9, 10)
    flags = review_flags(np.arange(10) % 5, conf, CFG)
    assert flags.sum() == 3
    assert flags[:3].all() and not flags[3:].any()


def test_forced_class_goes_first():
    pred = np.array([4, 0, 1, 2, 3, 4, 1, 2, 0, 3])
    conf = np.array([0.9, 0.3, 0.4, 0.5, 0.6, 0.9, 0.7, 0.8, 0.45, 0.65])
    cfg = {**CFG, "always_review_classes": ["650000+"]}
    flags = review_flags(pred, conf, cfg)
    assert flags.sum() == 3 and flags[[0, 5]].all()


def test_threshold_limits_flags():
    conf = np.array([0.2, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    flags = review_flags(np.zeros(10, dtype=int), conf, {**CFG, "confidence_threshold": 0.5})
    assert flags.sum() == 1 and flags[0]


def test_empty_and_small_batches():
    assert review_flags(np.array([]), np.array([]), CFG).shape == (0,)
    assert review_flags(np.array([2]), np.array([0.5]), CFG).sum() == 1  # ceil(0.3 * 1)
