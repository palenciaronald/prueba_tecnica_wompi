"""Retraining DAG with MANUAL APPROVAL before promoting the model.

    pipeline/run_dag.sh retrain 2026-02-02

The candidate is trained into ``models/candidate`` and compared with the current model. Promotion (register in MLflow and move
the ``champion`` alias) waits for a person: create the file ``pipeline/approvals/retrain_<date>.approved`` to approve. Without
approval the sensor times out and the current model stays. Nothing is promoted automatically.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.sensors.python import PythonSensor
from airflow.sdk import DAG

PROJECT = os.environ.get("PRICERANGE_HOME", str(Path(__file__).resolve().parents[2]))
RUN = f"cd {PROJECT} && env -u VIRTUAL_ENV uv run --no-sync python -m"
APPROVAL = f"{PROJECT}/pipeline/approvals/retrain_{{{{ ds }}}}.approved"


def _approved(path: str) -> bool:
    return Path(path).exists()


with DAG(
    dag_id="retrain",
    description="Train a candidate, compare it with the champion and wait for manual approval before promoting",
    schedule=None,  # triggered by a monitoring alert (performance, or stability repeated for two weeks)
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["pricerange", "retrain"],
) as dag:
    train = BashOperator(
        task_id="train_candidate",
        bash_command=f"{RUN} pricerange.cli train --model-dir {PROJECT}/models/candidate",
    )
    compare = BashOperator(
        task_id="compare_with_champion",
        bash_command=f"{RUN} pricerange.pipeline_tools compare --candidate {PROJECT}/models/candidate "
        f"--champion {PROJECT}/models --out {PROJECT}/lake/retrain/{{{{ ds }}}}.json",
    )
    wait_for_approval = PythonSensor(
        task_id="wait_for_manual_approval",
        python_callable=_approved,
        op_kwargs={"path": APPROVAL},
        poke_interval=30,
        timeout=int(os.environ.get("PRICERANGE_APPROVAL_TIMEOUT_S", timedelta(days=7).total_seconds())),
        mode="reschedule",
    )
    promote = BashOperator(
        task_id="promote_candidate",
        bash_command=f"cd {PROJECT} && env -u VIRTUAL_ENV uv run --no-sync --group tracking python -m pricerange.tracking.promote "
        f"--model-dir {PROJECT}/models/candidate "
        + ("--dry-run" if os.environ.get("PRICERANGE_PROMOTE_DRY_RUN") else ""),
    )
    train >> compare >> wait_for_approval >> promote
