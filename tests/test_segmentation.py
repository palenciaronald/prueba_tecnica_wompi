"""Segmentation and diagnosis: the target never forms the groups; metrics and decision rule on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from pricerange.evaluation.metrics import expected_calibration_error, qwk
from pricerange.features import FeatureBuilder
from pricerange.modeling.ordinal import OrdinalClassifier
from pricerange.segmentation import (
    SegmentationModel,
    SegmentedModel,
    align_labels,
    decide_segmentation,
    eta_squared,
    grid_majority,
    kmeans_sweep,
    null_silhouette,
    paired_diff,
    pca_projection,
    profile_segments,
    segment_matrix,
    segment_report,
    variable_contribution,
)
from pricerange.segmentation.clustering import FORBIDDEN, choose_k
from pricerange.segmentation.diagnosis import error_segments, fast_ece, fast_qwk
from tests.conftest import make_synthetic


def _blobs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(0, 1, (n, 4)), rng.normal(8, 1, (n, 4))])


def test_target_id_and_description_do_not_enter_the_clustering():
    df = make_synthetic(300, seed=1)
    for use_geo in (True, False):
        m = SegmentationModel(3, use_geo).fit(df)
        assert not set(FORBIDDEN) & set(m.feature_names_)
        mat, _, _ = segment_matrix(df, use_geo)
        assert not set(FORBIDDEN) & set(mat.columns)
    # Scrambling priceRange, uid and description leaves groups and matrix unchanged
    other = df.copy()
    rng = np.random.default_rng(0)
    other["priceRange"] = rng.permutation(other["priceRange"].to_numpy())
    other["uid"] = rng.permutation(other["uid"].to_numpy())
    other["description"] = "completely different text"
    a, b = SegmentationModel(3, False).fit(df), SegmentationModel(3, False).fit(other)
    assert np.array_equal(a.labels_, b.labels_)
    assert np.allclose(a.transform(df), b.transform(other))
    # ... and it fits and predicts without those columns existing at all
    bare = df.drop(columns=["priceRange", "uid", "description"])
    c = SegmentationModel(3, False).fit(bare)
    assert np.array_equal(c.labels_, a.labels_)
    assert np.array_equal(c.predict(bare), a.predict(df))


def test_geo_version_adds_only_latitude_and_longitude():
    df = make_synthetic(200)
    with_geo, _, _ = segment_matrix(df, True)
    no_geo, _, _ = segment_matrix(df, False)
    assert set(with_geo.columns) - set(no_geo.columns) == {"latitude", "longitude"}
    assert "log_lot" in no_geo.columns and "lotSizeSqFt" not in no_geo.columns


def test_learned_state_comes_from_the_fit_rows_only():
    df = make_synthetic(300, seed=2)
    train, valid = df.iloc[:200], df.iloc[200:]
    m = SegmentationModel(3, False).fit(train)
    changed = valid.assign(lotSizeSqFt=valid.lotSizeSqFt * 5)
    assert np.array_equal(m.labels_, SegmentationModel(3, False).fit(train).labels_)
    assert m.predict(valid).shape == (100,) and m.predict(changed).shape == (100,)


def test_sweep_finds_clear_groups_and_reports_instability_of_noise():
    x = _blobs()
    sw = kmeans_sweep(x, [2, 3], seeds=(0, 1, 2), n_boot=3)
    assert list(sw.columns[:5]) == ["k", "silhouette", "inertia", "min_size", "min_share"]
    two = sw[sw.k == 2].iloc[0]
    assert two.silhouette > 0.7 and two.ari_seeds > 0.95 and two.ari_boot > 0.95 and two.min_share == pytest.approx(0.5)
    noise = np.random.default_rng(0).normal(size=(800, 4))
    assert kmeans_sweep(noise, [2], seeds=(0, 1), n_boot=2).silhouette.iloc[0] < 0.3
    assert null_silhouette(x, [2]).silhouette_null.iloc[0] < two.silhouette


def test_choose_k_applies_the_rule_and_can_return_none():
    sw = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.3, 0.5, 0.4], "min_share": [0.3, 0.02, 0.2],
                       "ari_seeds": [0.95, 0.95, 0.9], "ari_boot": [0.9, 0.9, 0.85]})
    assert choose_k(sw) == 4                 # k=3 has a group under 5%
    assert choose_k(sw, min_stability=0.99) is None


def test_align_labels_recovers_a_permutation():
    ref = np.repeat([0, 1, 2], 50)
    perm = np.array([2, 0, 1])
    shuffled = perm[ref]
    assert np.array_equal(align_labels(ref, shuffled, 3)[shuffled], ref)


def test_pca_contribution_and_profile():
    df = make_synthetic(300, seed=3)
    m = SegmentationModel(3, False).fit(df)
    x = m.transform(df)
    coords, ratio = pca_projection(x)
    assert coords.shape == (300, 2) and 0 < ratio.sum() <= 1
    contrib = variable_contribution(x, m.labels_, m.feature_names_)
    assert contrib.sum() == pytest.approx(1.0)
    assert (eta_squared(x, m.labels_, m.feature_names_).between(0, 1)).all()
    prof = profile_segments(df, m.labels_)
    assert prof.n.sum() == 300 and prof.share.sum() == pytest.approx(1.0)
    assert "mediana_lotSizeSqFt" in prof.columns and "prop_hasSpa" in prof.columns
    assert not {"priceRange", "uid"} & set(prof.columns)


def test_grid_majority_returns_only_aggregates_with_support():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1, 500), rng.uniform(0, 1, 500)
    lab = (x > 0.5).astype(int)
    cells = grid_majority(x, y, lab, step=0.25, min_count=10)
    assert (cells.total >= 10).all() and set(cells.columns) == {"cx", "cy", "majority", "share", "total"}
    assert (cells.loc[cells.cx > 0.5, "majority"] == 1).all()


def test_fast_metrics_match_the_project_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 600)
    p = np.clip(y + rng.integers(-1, 2, 600), 0, 4)
    assert fast_qwk(y, p) == pytest.approx(qwk(y, p))
    proba = rng.dirichlet(np.ones(5), 600)
    conf, hit = proba.max(1), (proba.argmax(1) == y).astype(float)
    assert fast_ece(conf, hit) == pytest.approx(expected_calibration_error(y, proba), abs=0.01)


def test_segment_report_columns_intervals_and_bias():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.integers(0, 5, n)
    pred = np.clip(y + 1, 0, 4)                      # always one rank too high (except the top rank)
    proba = np.full((n, 5), 0.02)
    proba[np.arange(n), pred] = 0.92
    cost = np.where(pred == y, 0.0, 2.0)
    seg = np.where(y < 2, "bajo", "alto")
    rep = segment_report(y, proba, cost, seg, n_boot=200)
    assert set(rep.segmento) == {"bajo", "alto"} and rep.n.sum() == n
    for col in ("accuracy", "within1", "qwk", "big_errors", "over", "under", "bias", "ece", "cost"):
        assert {col, f"{col}_lo", f"{col}_hi"} <= set(rep.columns)
        assert ((rep[f"{col}_lo"] <= rep[col] + 1e-9) & (rep[col] <= rep[f"{col}_hi"] + 1e-9)).all()
    low = rep.set_index("segmento").loc["bajo"]
    assert low.over == pytest.approx(1.0) and low.under == 0 and low.bias == pytest.approx(1.0)


def test_paired_difference_and_decision_rule():
    rng = np.random.default_rng(2)
    base = rng.choice([0.0, 1.0, 2.0, 8.0], 2000)
    better = base - 0.5
    same = base + rng.normal(0, 0.01, 2000)
    d = paired_diff(better, base, n_boot=300)
    assert d["diff"] == pytest.approx(-500) and d["hi"] < 0 and d["p_below_zero"] == 1.0
    s = paired_diff(same, base, n_boot=300)
    assert s["lo"] < 0 < s["hi"]
    ok = pd.DataFrame({"segmento": ["a", "b"], "lo": [-5.0, -3.0], "hi": [1.0, 4.0]})
    bad = pd.DataFrame({"segmento": ["a", "b"], "lo": [-5.0, 2.0], "hi": [1.0, 9.0]})
    assert decide_segmentation(d, ok)["change_approach"] is True
    assert decide_segmentation(d, bad) == {"overall_interval_below_zero": True, "groups_clearly_worse": ["b"],
                                           "change_approach": False}
    assert decide_segmentation(s, ok)["change_approach"] is False


def test_error_segments_covers_the_requested_dimensions():
    df = make_synthetic(400, seed=4)
    y = df.priceRange.astype("category").cat.codes.to_numpy()
    proba = np.eye(5)[np.clip(y + (np.arange(400) % 3 == 0), 0, 4)] * 0.8 + 0.04
    rep = error_segments(df, y, proba, np.zeros(400), n_boot=30)
    assert set(rep.dimension) == {"rango real", "año de construcción", "tipo de inmueble", "tamaño del lote",
                                  "calificación escolar", "longitud"}
    assert rep[rep.dimension == "rango real"].n.sum() == 400
    assert set(rep[rep.dimension == "año de construcción"].segmento) == {"antes de 1970", "1970 o después"}


def _light_base():
    return Pipeline([("features", FeatureBuilder()),
                     ("model", OrdinalClassifier(HistGradientBoostingClassifier(max_iter=15, random_state=0)))])


@pytest.mark.parametrize("mode", ["feature", "per_group"])
def test_segmented_model_predicts_valid_probabilities(mode):
    df = make_synthetic(400, seed=5)
    y = df.priceRange.astype("category").cat.codes.to_numpy()
    m = SegmentedModel(_light_base(), 2, False, mode, min_rows=10).fit(df.iloc[:300], y[:300])
    p = m.predict_proba(df.iloc[300:].drop(columns="priceRange"))
    assert p.shape == (100, 5) and np.allclose(p.sum(axis=1), 1)


def test_group_too_small_for_every_threshold_falls_back_to_the_global_model():
    df = make_synthetic(300, seed=6)
    y = df.priceRange.astype("category").cat.codes.to_numpy()
    m = SegmentedModel(_light_base(), 2, False, "per_group", min_rows=10_000).fit(df, y)
    assert sorted(m.fallback_groups_) == [0, 1] and not m.group_models_
    assert np.allclose(m.predict_proba(df), m.global_.predict_proba(df))
