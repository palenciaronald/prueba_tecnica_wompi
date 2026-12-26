"""Audit sample, uid scored in several batches, lake layout and the monitoring simulation."""

import numpy as np
import pandas as pd
import pytest

from pricerange.cli import main
from pricerange.decision.audit import audit_sample
from pricerange.decision.cost import cost_per_1000, item_costs
from pricerange.lake import read_actuals, read_predictions, write_actuals, write_predictions
from pricerange.monitoring.joins import latest_prediction_before_sale
from tests.conftest import make_synthetic


def test_audit_sample_only_draws_from_not_reviewed_and_matches_rate():
    reviewed = np.zeros(20000, dtype=bool)
    reviewed[:6000] = True
    a = audit_sample(reviewed, rate=0.05, seed=42, key="2026-01-05")
    assert not (a & reviewed).any()
    assert abs(a.sum() / (~reviewed).sum() - 0.05) < 0.01
    assert (a == audit_sample(reviewed, rate=0.05, seed=42, key="2026-01-05")).all()      # reproducible per batch
    assert (a != audit_sample(reviewed, rate=0.05, seed=42, key="2026-01-12")).any()      # different between batches
    assert audit_sample(reviewed, rate=0.0).sum() == 0
    with pytest.raises(ValueError):
        audit_sample(reviewed, rate=1.5)


def test_audit_cost_is_part_of_the_policy_cost():
    cfg = {"review_cost": 1.0, "review_accuracy": 1.0, "error_cost_by_distance": [0, 2, 8, 8, 8], "error_cost_matrix": None,
           "per": 1000}
    y, pred = [0, 1, 0, 0], [0, 0, 0, 0]
    flags = [False, False, False, False]
    audit = [False, False, True, False]            # one correct estimate audited: it now costs a review (1) instead of 0
    assert cost_per_1000(y, pred, flags, cfg) == pytest.approx((0 + 2 + 0 + 0) / 4 * 1000)
    assert cost_per_1000(y, pred, flags, cfg, extra_review=audit) == pytest.approx((0 + 2 + 1 + 0) / 4 * 1000)
    assert item_costs(y, pred, flags, cfg, extra_review=audit).tolist() == [0.0, 2.0, 1.0, 0.0]


def _preds():
    return pd.DataFrame({
        "uid": [1, 1, 1, 2, 2, 3],
        "scoring_date": ["2026-01-05", "2026-01-12", "2026-01-19", "2026-01-05", "2026-01-12", "2026-01-19"],
        "model_version": ["v1", "v1", "v2", "v1", "v1", "v1"],
        "priceRange": ["0-250000", "250000-350000", "350000-450000", "0-250000", "0-250000", "650000+"],
    })


def test_latest_prediction_before_the_sale_is_used():
    actuals = pd.DataFrame({"uid": [1, 2, 3], "priceRange": ["350000-450000", "0-250000", "650000+"],
                            "sale_date": ["2026-01-15", "2026-02-01", "2026-01-19"]})
    j = latest_prediction_before_sale(_preds(), actuals).set_index("uid")
    assert j.loc[1, "scoring_date"] == "2026-01-12"      # uid 1 was scored three times; sold on the 15th: the 12th is the last before
    assert j.loc[2, "scoring_date"] == "2026-01-12"      # sold much later: its latest scoring
    assert 3 not in j.index                              # scored the same day it sold: not strictly before, no usable prediction
    assert j.loc[1, "actual"] == "350000-450000"


def test_without_sale_date_the_last_prediction_per_uid_is_used():
    actuals = pd.DataFrame({"uid": [1, 2], "priceRange": ["350000-450000", "0-250000"]})
    j = latest_prediction_before_sale(_preds(), actuals).set_index("uid")
    assert j.loc[1, "scoring_date"] == "2026-01-19" and j.loc[1, "model_version"] == "v2"


def test_same_day_two_model_versions_prefer_the_higher_version():
    p = pd.DataFrame({"uid": [1, 1], "scoring_date": ["2026-01-05"] * 2, "model_version": ["a", "b"],
                      "priceRange": ["0-250000", "650000+"]})
    a = pd.DataFrame({"uid": [1], "priceRange": ["650000+"], "sale_date": ["2026-02-01"]})
    assert latest_prediction_before_sale(p, a).priceRange.iloc[0] == "650000+"


def test_lake_partitions_by_date_and_version_and_keeps_old_versions(tmp_path):
    pytest.importorskip("pyarrow")
    base = pd.DataFrame({"uid": [1, 2], "priceRange": ["0-250000", "650000+"], "scoring_date": "2026-01-05", "model_version": "v1"})
    write_predictions(base, tmp_path)
    write_predictions(base.assign(model_version="v2"), tmp_path)             # new version: new partition, old one stays
    write_predictions(base.assign(scoring_date="2026-01-12"), tmp_path)
    got = read_predictions(tmp_path)
    assert len(got) == 6 and set(got.model_version) == {"v1", "v2"} and set(got.scoring_date) == {"2026-01-05", "2026-01-12"}
    assert (tmp_path / "predictions" / "scoring_date=2026-01-05" / "model_version=v1" / "predictions.parquet").exists()
    write_predictions(base, tmp_path)                                          # same partition again: idempotent
    assert len(read_predictions(tmp_path)) == 6
    write_actuals(pd.DataFrame({"uid": [1], "priceRange": ["0-250000"], "sale_date": ["2026-02-01"]}), tmp_path, "2026-02-02")
    assert len(read_actuals(tmp_path)) == 1


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    make_synthetic(600, seed=1).to_csv(d / "train.csv", index=False)
    assert main(["train", "--data", str(d / "train.csv"), "--model-dir", str(d / "m")]) == 0
    return d


def test_same_uid_in_several_batches_is_stored_and_crossed_by_the_last_scoring(trained, tmp_path):
    pytest.importorskip("pyarrow")
    from pricerange.monitoring.simulation import run_simulation

    sim = make_synthetic(400, seed=11)
    res = run_simulation(sim, model_dir=trained / "m", lake_dir=tmp_path, n_weeks=4)
    assert res["n_repeated_uid"] > 0                                   # updated properties arrive again
    lake = read_predictions(tmp_path)
    assert len(lake) == res["n_scored"] and lake.duplicated(["uid", "scoring_date", "model_version"]).sum() == 0
    assert lake.groupby("uid").size().max() > 1
    j = latest_prediction_before_sale(lake, res["actuals"])
    assert j.uid.is_unique and len(j) <= res["actuals"].uid.nunique()
    merged = j.merge(res["actuals"][["uid", "sale_date"]], on="uid")
    assert (pd.to_datetime(merged.scoring_date) < pd.to_datetime(merged.sale_date)).all()   # never a prediction after the sale
    # and it really is the LAST one before the sale
    for _, r in merged.sample(min(30, len(merged)), random_state=0).iterrows():
        older = lake[(lake.uid == r.uid) & (pd.to_datetime(lake.scoring_date) < pd.Timestamp(r.sale_date))]
        assert r.scoring_date == older.scoring_date.max()


def test_simulation_alerts_only_on_the_injected_fault_and_names_an_action(tmp_path):
    from pricerange.monitoring.simulation import run_simulation

    # The lot size must drive the price here; otherwise a wrong unit cannot hurt accuracy and the check below is noise.
    heavy_lot = 1 / 1500
    make_synthetic(600, seed=1, lot_weight=heavy_lot).to_csv(tmp_path / "train.csv", index=False)
    assert main(["train", "--data", str(tmp_path / "train.csv"), "--model-dir", str(tmp_path / "m")]) == 0
    sim = make_synthetic(2400, seed=12, lot_weight=heavy_lot)
    res = run_simulation(sim, model_dir=tmp_path / "m", n_weeks=4, drift_week=3)
    weekly = {w["week"]: w for w in res["weekly"]}
    assert weekly[3]["simulated_drift"] and weekly[3]["alerts"] and weekly[3]["actions"]
    assert any("lotSizeSqFt" in a for a in weekly[3]["alerts"])
    for k in (1, 2, 4):
        assert not weekly[k]["simulated_drift"] and not weekly[k]["alerts"]
    full = {r["scoring_date"]: r for r in res["releases"]["full release"]["performance"]}
    drift_acc = full[weekly[3]["scoring_date"]]["accuracy"]
    normal_acc = np.mean([full[weekly[k]["scoring_date"]]["accuracy"] for k in (1, 2, 4)])
    assert drift_acc < normal_acc                                      # the fault shows up in performance once prices arrive
