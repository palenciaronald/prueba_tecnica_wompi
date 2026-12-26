"""Feature builder: no leakage from validation rows or from a row's own label (neighbour-price features)."""

import numpy as np
import pytest

from pricerange.features import FeatureBuilder
from tests.conftest import make_synthetic


def _xy():
    df = make_synthetic(300, seed=5)
    y = df["priceRange"].astype("category").cat.codes.to_numpy()
    return df, y


def test_neighbor_feature_excludes_the_row_itself():
    df, y = _xy()
    fb = FeatureBuilder(groups=("base", "neighbors"))
    train = fb.fit_transform(df, y)
    y2 = y.copy()
    y2[0] = (y[0] + 3) % 5   # change only the label of row 0
    train2 = FeatureBuilder(groups=("base", "neighbors")).fit_transform(df, y2)
    assert train.loc[df.index[0], "nbr_mean_rank"] == pytest.approx(train2.loc[df.index[0], "nbr_mean_rank"])
    # ... while it does move the feature of other rows that have row 0 as a neighbour
    assert not np.allclose(train["nbr_mean_rank"].to_numpy(), train2["nbr_mean_rank"].to_numpy())


def test_validation_rows_never_see_validation_labels():
    df, y = _xy()
    tr, va = np.arange(200), np.arange(200, 300)
    fb = FeatureBuilder(groups=("base", "neighbors")).fit(df.iloc[tr], y[tr])
    a = fb.transform(df.iloc[va])
    # labels of the validation rows are never passed to the builder, so any change to them cannot matter
    y_val_changed = y.copy()
    y_val_changed[va] = (y_val_changed[va] + 2) % 5
    fb2 = FeatureBuilder(groups=("base", "neighbors")).fit(df.iloc[tr], y_val_changed[tr])
    b = fb2.transform(df.iloc[va])
    assert np.allclose(a["nbr_mean_rank"], b["nbr_mean_rank"])


def test_transform_alone_uses_all_training_neighbours():
    df, y = _xy()
    fb = FeatureBuilder(groups=("base", "neighbors")).fit(df, y)
    loo, plain = fb.fit_transform(df, y), fb.transform(df)
    # without leave-one-out the row finds itself, so its own label leaks: the two versions differ
    assert not np.allclose(loo["nbr_mean_rank"], plain["nbr_mean_rank"])


def test_neighbors_group_requires_the_target():
    df, _ = _xy()
    with pytest.raises(ValueError, match="target"):
        FeatureBuilder(groups=("base", "neighbors")).fit(df)


def test_drop_removes_columns_and_config_groups_are_the_default():
    df, y = _xy()
    fb = FeatureBuilder(drop=("home_age", "log_lot")).fit(df, y)
    cols = fb.transform(df).columns
    assert "home_age" not in cols and "log_lot" not in cols and "yearBuilt" in cols
    assert "uid" not in cols and "priceRange" not in cols
