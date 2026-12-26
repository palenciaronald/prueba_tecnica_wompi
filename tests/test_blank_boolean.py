from pricerange.data.load import validate_frame
from tests.conftest import make_synthetic


def test_blank_boolean_is_accepted(tmp_path):
    import pandas as pd

    df = make_synthetic(20, with_target=False).astype({"hasSpa": object})
    df.loc[0, "hasSpa"] = None
    df.to_csv(tmp_path / "lote.csv", index=False)
    out = validate_frame(pd.read_csv(tmp_path / "lote.csv"))
    assert out["hasSpa"].isna().sum() == 1
    assert out["hasSpa"].astype(float).dropna().isin([0.0, 1.0]).all()
