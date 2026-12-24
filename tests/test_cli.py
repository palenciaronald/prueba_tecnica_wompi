import pandas as pd
import pytest

from pricerange.cli import main
from pricerange.config import load_config


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from tests.conftest import make_synthetic

    d = tmp_path_factory.mktemp("e2e")
    make_synthetic(400, seed=1).to_csv(d / "train.csv", index=False)
    make_synthetic(60, seed=2, with_target=False).to_csv(d / "batch.csv", index=False)
    assert main(["train", "--data", str(d / "train.csv"), "--model-dir", str(d / "models")]) == 0
    return d


def test_train_writes_artifact_and_metadata(trained):
    import json

    assert (trained / "models" / "model.joblib").exists()
    meta = json.loads((trained / "models" / "metadata.json").read_text())
    for key in ("version", "created_at", "seed", "features", "params", "cv_metrics", "reference_distributions"):
        assert key in meta
    assert meta["seed"] == 42 and "uid" not in meta["features"]
    assert meta["n_train"] == 320  # 80% of 400: the test partition is never used to fit


def test_predict_end_to_end(trained):
    out = trained / "pred.csv"
    code = main(["predict", "--input", str(trained / "batch.csv"), "--output", str(out),
                 "--model-dir", str(trained / "models")])
    assert code == 0
    pred = pd.read_csv(out)
    batch = pd.read_csv(trained / "batch.csv")
    assert list(pred.columns[:2]) == ["uid", "priceRange"]
    assert pred.uid.tolist() == batch.uid.tolist()
    assert set(pred.priceRange) <= set(load_config("data")["class_order"])
    assert {"confidence", "needs_review", "model_version", "scoring_date"} <= set(pred.columns)
    assert pred[[f"p_{k}" for k in range(5)]].sum(axis=1).round(3).eq(1).all()


def test_missing_column_fails_and_writes_nothing(trained, capsys):
    bad = pd.read_csv(trained / "batch.csv").drop(columns=["avgSchoolRating"])
    bad.to_csv(trained / "bad.csv", index=False)
    out = trained / "bad_pred.csv"
    code = main(["predict", "--input", str(trained / "bad.csv"), "--output", str(out),
                 "--model-dir", str(trained / "models")])
    assert code != 0
    assert "avgSchoolRating" in capsys.readouterr().err
    assert not out.exists()


def test_unseen_categories_and_null_description(trained):
    from pricerange.predict import predict_frame

    batch = pd.read_csv(trained / "batch.csv").head(5)
    batch["city"] = "new town"
    batch["description"] = None
    out = predict_frame(batch, model_dir=trained / "models")
    assert len(out) == 5 and out.priceRange.notna().all()


def test_empty_batch_and_duplicated_uid(trained):
    from pricerange.data import SchemaError
    from pricerange.predict import predict_frame

    batch = pd.read_csv(trained / "batch.csv")
    assert len(predict_frame(batch.head(0), model_dir=trained / "models")) == 0
    dup = pd.concat([batch.head(2), batch.head(1)])
    with pytest.raises(SchemaError):
        predict_frame(dup, model_dir=trained / "models")
