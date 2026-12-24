import pandas as pd
import pytest

from pricerange.data import SchemaError, make_split, mask_prices, validate_frame
from pricerange.data.load import load_raw


def test_valid_frame_passes(synthetic):
    assert validate_frame(synthetic, with_target=True) is synthetic


def test_missing_column_is_named(synthetic):
    with pytest.raises(SchemaError, match="hasSpa"):
        validate_frame(synthetic.drop(columns=["hasSpa"]))


def test_duplicated_and_null_uid(synthetic):
    dup = synthetic.copy()
    dup.loc[1, "uid"] = dup.loc[0, "uid"]
    with pytest.raises(SchemaError, match="Duplicated"):
        validate_frame(dup)
    nul = synthetic.copy()
    nul.loc[0, "uid"] = None
    with pytest.raises(SchemaError, match="Null"):
        validate_frame(nul)


def test_invalid_target_and_non_numeric(synthetic):
    bad = synthetic.copy()
    bad.loc[0, "priceRange"] = "unknown"
    with pytest.raises(SchemaError, match="priceRange"):
        validate_frame(bad, with_target=True)
    txt = synthetic.copy()
    txt["lotSizeSqFt"] = "big"
    with pytest.raises(SchemaError, match="lotSizeSqFt"):
        validate_frame(txt)


def test_target_not_required_for_inference(synthetic_no_target):
    validate_frame(synthetic_no_target, with_target=False)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.csv")


@pytest.mark.parametrize(
    "text",
    ["Priced at $450,000 now", "reduced to 399k!", "about $1.2M", "asking 450000.", "$ 2,100/mo"],
)
def test_price_amounts_are_masked(text):
    out = mask_prices(pd.Series([text])).iloc[0]
    assert "PRICEAMT" in out
    assert not any(ch.isdigit() for ch in out)


@pytest.mark.parametrize("text", ["2,500 sq ft home", "lot 10,000 SF", "built 1998"])
def test_sizes_and_years_are_kept(text):
    assert mask_prices(pd.Series([text])).iloc[0] == text


def test_null_description_becomes_empty():
    assert mask_prices(pd.Series([None, float("nan")])).tolist() == ["", ""]


def test_uid_is_not_a_predictor():
    from pricerange.features import PREDICTOR_EXCLUDE

    assert "uid" in PREDICTOR_EXCLUDE and "priceRange" in PREDICTOR_EXCLUDE


def test_split_is_stratified_disjoint_and_reproducible(synthetic):
    a_train, a_test = make_split(synthetic)
    b_train, b_test = make_split(synthetic)
    assert len(a_test) == pytest.approx(0.2 * len(synthetic), abs=2)
    assert set(a_train.uid).isdisjoint(a_test.uid)
    assert a_test.uid.tolist() == b_test.uid.tolist()
    full = synthetic.priceRange.value_counts(normalize=True)
    part = a_test.priceRange.value_counts(normalize=True)
    assert (full - part).abs().max() < 0.03
