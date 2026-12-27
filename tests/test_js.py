import numpy as np
import pytest

from pricerange.monitoring.drift import js_divergence, js_threshold


def test_js_limits():
    assert js_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert js_divergence([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert js_divergence([0.2, 0.8], [0.6, 0.4]) == pytest.approx(js_divergence([0.6, 0.4], [0.2, 0.8]))


def test_js_threshold_separates_noise_from_change():
    ref = [0.25, 0.25, 0.25, 0.25]
    limit = js_threshold(ref, n=500, quantile=0.99, n_sim=5000, seed=1)
    same = np.random.default_rng(7).multinomial(500, ref) / 500
    assert js_divergence(ref, same) < limit
    assert js_divergence(ref, [0.55, 0.15, 0.15, 0.15]) > limit
    assert js_threshold(ref, n=5000, quantile=0.99, n_sim=5000, seed=1) < limit
