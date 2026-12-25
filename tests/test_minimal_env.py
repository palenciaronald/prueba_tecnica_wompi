"""Training and prediction must work WITHOUT MLflow, dbt, Airflow, DuckDB or PyArrow (the five-minute review path)."""

import subprocess
import sys

from tests.conftest import make_synthetic

BLOCK = """
import sys, importlib.abc
class Blocker(importlib.abc.MetaPathFinder):
    BLOCKED = {"mlflow", "dbt", "airflow", "duckdb", "pyarrow"}
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.BLOCKED:
            raise ImportError(f"{name} is blocked in this test")
sys.meta_path.insert(0, Blocker())
"""


def test_train_and_predict_without_the_optional_groups(tmp_path):
    make_synthetic(400, seed=1).to_csv(tmp_path / "train.csv", index=False)
    make_synthetic(40, seed=2, with_target=False).to_csv(tmp_path / "in.csv", index=False)
    code = BLOCK + f"""
from pricerange.cli import main
assert main(["train", "--data", r"{tmp_path / 'train.csv'}", "--model-dir", r"{tmp_path / 'm'}"]) == 0
assert main(["predict", "--input", r"{tmp_path / 'in.csv'}", "--output", r"{tmp_path / 'out.csv'}", "--model-dir", r"{tmp_path / 'm'}"]) == 0
for mod in ("mlflow", "dbt", "airflow", "duckdb", "pyarrow"):
    assert mod not in sys.modules, mod
print("ok")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-1500:]
    assert (tmp_path / "out.csv").exists()
