"""dbt quality tests and curated marts (DuckDB on a temporary lake), and the DAGs' structure."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from pricerange.cli import main
from pricerange.config import ROOT
from pricerange.lake import write_raw_batch
from tests.conftest import make_synthetic

pytest.importorskip("dbt.cli.main")
pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from pricerange.pipeline_tools import run_dbt  # noqa: E402


def _batch(n=60, seed=3):
    return make_synthetic(n, seed=seed, with_target=False)


def _staging_ok(tmp_path, df, name="batch.csv"):
    write_raw_batch(df, tmp_path, "2026-01-05", name)
    return run_dbt("staging", tmp_path) == 0


def test_a_valid_batch_passes_the_staging_quality_tests(tmp_path):
    assert _staging_ok(tmp_path, _batch())
    staged = pd.read_parquet(tmp_path / "staging" / "stg_properties.parquet")
    assert len(staged) == 60 and {"ingest_date", "source_file", "is_simulated"} <= set(staged.columns)
    assert "priceRange" not in staged.columns


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.assign(yearBuilt=[3000] + list(d.yearBuilt[1:])),   # impossible value
        lambda d: pd.concat([d, d.head(1)]),                            # same uid twice in one batch
        lambda d: d.assign(uid=[None] + list(d.uid[1:])),               # null uid
        lambda d: d.assign(city=[None] + list(d.city[1:])),             # null city
    ],
    ids=["impossible year", "duplicated uid in a batch", "null uid", "null city"],
)
def test_a_bad_batch_stops_the_pipeline_at_staging(tmp_path, mutate):
    assert not _staging_ok(tmp_path, mutate(_batch()))


def test_the_same_uid_in_a_later_batch_is_allowed(tmp_path):
    df = _batch()
    write_raw_batch(df, tmp_path, "2026-01-05")
    write_raw_batch(df.head(10), tmp_path, "2026-01-12")
    assert run_dbt("staging", tmp_path) == 0
    assert len(pd.read_parquet(tmp_path / "staging" / "stg_properties.parquet")) == 70


def test_dbt_marts_agree_with_the_python_monitoring(tmp_path):
    import duckdb

    from pricerange.monitoring.simulation import run_simulation

    d = tmp_path / "m"
    make_synthetic(600, seed=1).to_csv(tmp_path / "train.csv", index=False)
    assert main(["train", "--data", str(tmp_path / "train.csv"), "--model-dir", str(d)]) == 0
    lake = tmp_path / "lake"
    res = run_simulation(make_synthetic(1200, seed=21), model_dir=d, lake_dir=lake)
    assert run_dbt("price_ranges marts", lake) == 0
    con = duckdb.connect(str(lake / "warehouse.duckdb"), read_only=True)
    sql = con.sql("select cast(scoring_date as varchar), accuracy, n_matched from mart_weekly_performance").fetchall()
    py = {r["scoring_date"]: r for r in res["releases"]["full release"]["performance"]}
    assert len(sql) == len(py)
    for sd, acc, n in sql:
        assert n == py[sd]["n_matched"] and acc == pytest.approx(py[sd]["accuracy"])
    # the last prediction BEFORE the sale: the mart never uses a later one
    assert con.sql("select count(*) from mart_prediction_vs_actual where scoring_date >= sale_date").fetchall()[0][0] == 0


AIRFLOW_PY = ROOT / "pipeline" / ".airflow-venv" / "bin" / "python"


@pytest.mark.skipif(not AIRFLOW_PY.exists(), reason="Airflow environment not created (see pipeline/README.md)")
def test_dags_import_and_have_the_expected_shape(tmp_path):
    code = (
        "import os, sys;"
        f"os.environ['AIRFLOW_HOME']=r'{tmp_path}';"
        f"from airflow.models import DagBag; b=DagBag(dag_folder=r'{ROOT / 'pipeline' / 'dags'}', include_examples=False);"
        "assert not b.import_errors, b.import_errors;"
        "w=b.dags['score_weekly']; r=b.dags['retrain'];"
        "print([t.task_id for t in w.topological_sort()]); print([t.task_id for t in r.topological_sort()])"
    )
    out = subprocess.run([str(AIRFLOW_PY), "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("['")]
    assert lines[0] == "['fetch_batch', 'ingest', 'dbt_staging', 'score', 'release_actuals', 'dbt_marts', 'monitor']"
    assert lines[1] == "['train_candidate', 'compare_with_champion', 'wait_for_manual_approval', 'promote_candidate']"
    # promotion waits for a person
    assert "PythonSensor" in (ROOT / "pipeline" / "dags" / "retrain.py").read_text()
    assert Path(ROOT / "pipeline" / "dags" / "score_weekly.py").exists()
