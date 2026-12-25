"""Promote a candidate model: register it and move the ``champion`` alias.

Run ONLY after the manual approval of the retrain DAG.

uv run --group tracking python -m pricerange.tracking.promote --model-dir models/candidate
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from pricerange.config import ROOT
from pricerange.predict import load_artifact
from pricerange.tracking.mlflow_utils import _git_commit, configure_mlflow, set_experiment

MODEL_NAME = "pricerange"


def promote(model_dir: Path, replace_models_dir: bool = True, dry_run: bool = False) -> dict:
    model, meta = load_artifact(model_dir)
    if dry_run:  # only for testing the DAG: nothing is registered and models/ is not touched
        out = {"dry_run": True, "would_promote": meta["version"]}
        print(json.dumps(out))
        return out
    configure_mlflow()
    set_experiment("pricerange-registro")
    with mlflow.start_run(run_name=f"promotion {meta['version']}") as run:
        mlflow.log_params({"variant": meta.get("variant"), "temperature": meta["calibration"]["temperature"]})
        mlflow.log_metrics({"cv_qwk": meta["cv_metrics"]["qwk"], "cv_cost_per_1000": meta["cv_cost_per_1000"]})
        mlflow.set_tags({"git_commit": _git_commit(), "phase": "retrain-promotion"})
        mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME, serialization_format="cloudpickle"
        )
    client = MlflowClient()
    latest = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
    client.set_registered_model_alias(MODEL_NAME, "champion", str(latest))
    if replace_models_dir:
        for name in ("model.joblib", "metadata.json"):
            shutil.copyfile(model_dir / name, ROOT / "models" / name)
    out = {"registry_version": latest, "model_version": meta["version"], "mlflow_run_id": run.info.run_id}
    print(json.dumps(out, indent=2))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--dry-run", action="store_true", help="do not register or copy anything (DAG test)")
    a = p.parse_args(argv)
    promote(Path(a.model_dir), dry_run=a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
