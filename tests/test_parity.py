import io

import pandas as pd
from streamlit.testing.v1 import AppTest

from pricerange.cli import main
from pricerange.config import ROOT
from pricerange.ui import score_record, score_upload
from tests.conftest import make_synthetic


def test_app_scoring_matches_cli_for_every_record(tmp_path):
    make_synthetic(400, seed=1).to_csv(tmp_path / "train.csv", index=False)
    main(["train", "--data", str(tmp_path / "train.csv"), "--model-dir", str(tmp_path / "m")])
    batch = make_synthetic(120, seed=5, with_target=False)
    batch.to_csv(tmp_path / "in.csv", index=False)
    main(["predict", "--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "cli.csv"),
          "--model-dir", str(tmp_path / "m"), "--scoring-date", "2026-01-05"])
    cli = pd.read_csv(tmp_path / "cli.csv")
    app = score_upload(io.StringIO(batch.to_csv(index=False)), model_dir=tmp_path / "m").assign(scoring_date="2026-01-05")
    assert (app.priceRange.to_numpy() == cli.priceRange.to_numpy()).mean() == 1.0
    assert (app.uid.to_numpy() == cli.uid.to_numpy()).all()
    assert (app.needs_review.to_numpy() == cli.needs_review.to_numpy()).all()
    one = score_record(batch.iloc[0].to_dict(), model_dir=tmp_path / "m")
    assert one.priceRange.iloc[0] == cli.priceRange.iloc[0]


def test_app_runs_and_uses_shared_functions():
    app_path = str(ROOT / "app" / "streamlit_app.py")
    src = open(app_path).read()
    assert "score_upload" in src and "score_record" in src and "predict_frame" not in src.replace("pricerange.ui", "")
    at = AppTest.from_file(app_path, default_timeout=60).run()
    assert not at.exception
    labels = [sb.label for sb in at.selectbox]
    assert "Ciudad" in labels and "Tipo de inmueble" in labels  # drop-downs, not free text
    city = next(sb for sb in at.selectbox if sb.label == "Ciudad")
    assert "austin" in city.options and "other" in city.options
