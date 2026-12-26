import numpy as np
import pandas as pd
import pytest

from pricerange.modeling.calibration import apply_temperature, crossfit_calibration, fit_temperature
from pricerange.modeling.tournament import select_finalists


def test_temperature_fixes_overconfident_probabilities():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 5, n)
    logits = rng.normal(0, 1, (n, 5))
    logits[np.arange(n), y] += 1.0                     # true signal
    p = np.exp(logits * 3) / np.exp(logits * 3).sum(1, keepdims=True)   # sharpened: overconfident
    t = fit_temperature(p, y)
    assert t > 1.5                                     # needs softening
    cal = apply_temperature(p, t)
    assert cal.max(1).mean() < p.max(1).mean()
    assert np.allclose(cal.sum(1), 1)
    assert apply_temperature(p, 1.0) == pytest.approx(p)


def test_crossfit_never_uses_the_fold_it_calibrates():
    rng = np.random.default_rng(1)
    n = 500
    y = rng.integers(0, 5, n)
    p = rng.dirichlet(np.ones(5), n)
    folds = [(None, np.arange(i, n, 5)) for i in range(5)]
    cal, temps = crossfit_calibration(p, y, folds)
    assert len(temps) == 5 and cal.shape == p.shape
    y2 = y.copy()
    y2[folds[0][1]] = (y2[folds[0][1]] + 1) % 5        # altering fold 0's labels must not change fold 0's calibration
    cal2, _ = crossfit_calibration(p, y2, folds)
    assert np.allclose(cal[folds[0][1]], cal2[folds[0][1]])


def test_select_finalists_by_cost_with_qwk_margin():
    from pricerange.config import load_config

    margin = load_config("model")["selection"]["qwk_margin"]
    s = pd.DataFrame({
        "variant": ["a", "b", "c", "d", "base"], "baseline": [False, False, False, False, True],
        "qwk": [0.83, 0.83 - margin / 2, 0.83 - 2 * margin, 0.829, 0.0], "cost_per_1000": [900, 880, 100, 950, 10],
    })
    fin, thr = select_finalists(s)
    assert thr == pytest.approx(0.83 - margin)
    assert list(fin.variant) == ["b", "a", "d"]        # c is cheap but too far from the best QWK; baseline excluded


def test_tracking_roundtrip_in_a_temporary_database(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from pricerange.tracking.mlflow_utils import configure_mlflow, data_fingerprint, log_run, runs_table, set_experiment

    configure_mlflow(tmp_path / "t.db")
    set_experiment("unit-test", artifact_dir=tmp_path / "art")
    frame = pd.DataFrame({"uid": [3, 1, 2], "x": [1, 2, 3]})
    fp = data_fingerprint(frame)
    assert fp == data_fingerprint(frame.sample(frac=1, random_state=0))   # order does not matter
    per_fold = pd.DataFrame({"fold": [0, 1], "qwk": [0.8, 0.82]})
    log_run("r1", {"model": "lgbm", "n": 3}, {"qwk": 0.81, "cost": 900.0}, tags={"phase": "t"}, per_fold=per_fold,
            fingerprint=fp)
    runs = runs_table("unit-test")
    assert len(runs) == 1
    assert runs["params.model"].iloc[0] == "lgbm" and runs["metrics.qwk"].iloc[0] == pytest.approx(0.81)
    assert runs["tags.data_fingerprint"].iloc[0] == fp
    assert "tags.git_commit" in runs.columns
    assert mlflow.get_tracking_uri().endswith("t.db")
