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


def test_make_partitions_80_10_10_no_overlap():
    from pricerange.data import make_partitions, make_split
    from tests.conftest import make_synthetic

    df = make_synthetic(1000, seed=3)
    dev, test, sim = make_partitions(df)
    assert (len(dev), len(test), len(sim)) == (800, 100, 100)
    ids = [set(x.uid) for x in (dev, test, sim)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert set.union(*ids) == set(df.uid)
    old_train, old_test = make_split(df)
    assert set(dev.uid) == set(old_train.uid)  # the 80% is the same as in iteration 1
    assert set(test.uid) | set(sim.uid) == set(old_test.uid)
    dev2, test2, sim2 = make_partitions(df)
    assert list(test.uid) == list(test2.uid) and list(sim.uid) == list(sim2.uid)  # reproducible


def test_has_spa_must_be_boolean():
    import pytest

    from pricerange.data import SchemaError, validate_frame
    from tests.conftest import make_synthetic

    df = make_synthetic(20, with_target=False)
    validate_frame(df)
    df["hasSpa"] = df["hasSpa"].map({True: "yes", False: "no"})
    with pytest.raises(SchemaError, match="hasSpa"):
        validate_frame(df)
    df["hasSpa"] = [1, 0] * 10
    validate_frame(df)


def test_header_only_csv_is_named(synthetic_no_target, tmp_path, capsys):
    from pricerange.cli import main

    source = tmp_path / "header_only.csv"
    synthetic_no_target.head(0).to_csv(source, index=False)
    out = tmp_path / "out.csv"
    assert main(["predict", "--input", str(source), "--output", str(out)]) == 2
    assert "no rows" in capsys.readouterr().err
    assert not out.exists()


def test_empty_and_header_less_csv(tmp_path, capsys):
    from pricerange.cli import main

    empty = tmp_path / "empty.csv"
    empty.write_text("")
    out = tmp_path / "out.csv"
    assert main(["predict", "--input", str(empty), "--output", str(out)]) == 2
    assert "empty" in capsys.readouterr().err
    assert not out.exists()
    assert main(["train", "--data", str(empty)]) == 2
    assert "empty" in capsys.readouterr().err


def test_impossible_values_are_rejected_and_named():
    from pricerange.data import impossible_values
    from tests.conftest import make_synthetic

    df = make_synthetic(20, with_target=False)
    assert impossible_values(df) == {}
    df.loc[0, "yearBuilt"] = 3000
    df.loc[1, "numOfBedrooms"] = -2
    df.loc[2, "latitude"] = 120.0
    assert impossible_values(df) == {"latitude": 1, "yearBuilt": 1, "numOfBedrooms": 1}
    with pytest.raises(SchemaError, match="yearBuilt"):
        validate_frame(df)


@pytest.mark.parametrize("text", ["Priced in the mid 400s", "low 500 range home", "Great value in the 300s", "asking $450,000"])
def test_price_brackets_are_masked(text):
    from pricerange.data.masking import TOKEN, mask_text

    assert TOKEN.strip() in mask_text(text)


def test_decades_and_sizes_are_not_masked():
    from pricerange.data.masking import mask_text

    assert mask_text("Built in the 1990s with 2,400 sq ft") == "Built in the 1990s with 2,400 sq ft"
