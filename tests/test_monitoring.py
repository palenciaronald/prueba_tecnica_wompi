import numpy as np
import pandas as pd
import pytest

from pricerange.cli import main
from pricerange.monitoring.drift import psi
from pricerange.monitoring.run import run_monitor
from pricerange.predict import predict_frame
from tests.conftest import make_synthetic


def test_psi_identical_and_shifted():
    p = np.array([0.2, 0.3, 0.5])
    assert psi(p, p) == pytest.approx(0.0, abs=1e-9)
    assert psi(p, np.array([0.6, 0.3, 0.1])) > 0.25


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("mon")
    make_synthetic(600, seed=1).to_csv(d / "train.csv", index=False)
    assert main(["train", "--data", str(d / "train.csv"), "--model-dir", str(d / "m")]) == 0
    return d


def _score(d, batch, name):
    batch.to_csv(d / f"{name}_in.csv", index=False)
    predict_frame(batch, model_dir=d / "m", scoring_date="2026-01-05").to_csv(d / f"{name}_pred.csv", index=False)
    return d / f"{name}_pred.csv", d / f"{name}_in.csv"


def test_stable_batch_has_no_alerts(setup):
    pred, inp = _score(setup, make_synthetic(500, seed=7, with_target=False), "ok")
    rep = run_monitor(pred, None, inp, setup / "m", setup / "out")
    assert rep["alerts"] == []


def test_altered_batch_raises_alerts(setup):
    bad = make_synthetic(500, seed=8, with_target=False)
    bad["lotSizeSqFt"] = bad["lotSizeSqFt"] * 6
    bad["numOfBedrooms"] = 6
    bad["city"] = "elsewhere"
    pred, inp = _score(setup, bad, "bad")
    rep = run_monitor(pred, None, inp, setup / "m", setup / "out")
    assert any("CSI" in a for a in rep["alerts"])
    assert rep["csi"]["lotSizeSqFt"]["status"] == "alert"


def test_performance_with_actuals(setup):
    batch = make_synthetic(300, seed=9)
    pred, inp = _score(setup, batch.drop(columns=["priceRange"]), "perf")
    batch[["uid", "priceRange"]].to_csv(setup / "actuals.csv", index=False)
    rep = run_monitor(pred, setup / "actuals.csv", inp, setup / "m", setup / "out")
    row = rep["performance"][0]
    assert row["scoring_date"] == "2026-01-05" and row["n_matched"] == 300
    assert 0 <= row["accuracy"] <= 1 and row["qwk"] is not None


def test_partial_actuals_and_cli(setup, capsys):
    pred = setup / "perf_pred.csv"
    pd.read_csv(setup / "actuals.csv").head(50).to_csv(setup / "part.csv", index=False)
    code = main(["monitor", "--predictions", str(pred), "--actuals", str(setup / "part.csv"),
                 "--output-dir", str(setup / "out"), "--model-dir", str(setup / "m")])
    assert code == 0
    assert "alerts" in capsys.readouterr().out
