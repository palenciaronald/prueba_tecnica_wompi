"""Weekly scoring DAG: ingest, dbt staging (quality tests), ML pipeline (score), curated marts and monitoring.

Local run (SC-104), one week of the SIMULATED production:

    pipeline/run_dag.sh score_weekly 2026-01-19 '{"week": 3}'

The DAG only calls commands (``pricerange.pipeline_tools`` and ``pricerange.cli``): the logic lives in the project and is
tested there. The arrival of the file is a step BEFORE dbt. In AWS this design maps to: S3 event or EventBridge schedule ->
MWAA -> Glue/Athena (dbt-athena) -> SageMaker/ECS batch for scoring; none of it is deployed here.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from airflow.models.param import Param
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJECT = os.environ.get("PRICERANGE_HOME", str(Path(__file__).resolve().parents[2]))
LAKE = f"{PROJECT}/lake"
RUN = f"cd {PROJECT} && env -u VIRTUAL_ENV uv run --no-sync python -m"
# Scoring date of the simulated production: week 1 is 2026-01-05 and each week adds 7 days.
SCORING_DATE = "{{ macros.ds_add('2026-01-05', (params.week - 1) * 7) }}"

with DAG(
    dag_id="score_weekly",
    description="Weekly batch scoring of the simulated production, with dbt quality tests and monitoring",
    schedule=None,  # in production: weekly (the arrival of the file triggers it); here it is run on demand
    start_date=datetime(2026, 1, 1),
    catchup=False,
    params={
        "week": Param(1, type="integer", minimum=1, maximum=4, description="Week of the simulated production"),
        "drift_week": Param(3, type="integer", description="Week that carries the SIMULATED injected fault (0 = none)"),
    },
    tags=["pricerange", "batch"],
) as dag:
    fetch = BashOperator(
        task_id="fetch_batch",
        bash_command=f"{RUN} pricerange.pipeline_tools --lake-dir {LAKE} fetch-batch --week {{{{ params.week }}}} "
        f"--drift-week {{{{ params.drift_week }}}}",
    )
    ingest = BashOperator(
        task_id="ingest",
        bash_command=f"{RUN} pricerange.pipeline_tools --lake-dir {LAKE} ingest "
        f"--source $(ls {LAKE}/inbox/batch_week{{{{ params.week }}}}*.csv | head -1) --ingest-date {SCORING_DATE}",
    )
    dbt_staging = BashOperator(
        task_id="dbt_staging",
        bash_command=f"{RUN} pricerange.pipeline_tools --lake-dir {LAKE} dbt --select staging",
    )
    score = BashOperator(
        task_id="score",
        bash_command=f"{RUN} pricerange.cli predict --input {LAKE}/staging/stg_properties.parquet --ingest-date {SCORING_DATE} "
        f"--scoring-date {SCORING_DATE} --output {LAKE}/scored/week{{{{ params.week }}}}.csv --lake-dir {LAKE}",
    )
    release_actuals = BashOperator(
        task_id="release_actuals",
        bash_command=f"{RUN} pricerange.pipeline_tools --lake-dir {LAKE} release-actuals --as-of {SCORING_DATE}",
    )
    dbt_marts = BashOperator(
        task_id="dbt_marts",
        bash_command=f"{RUN} pricerange.pipeline_tools --lake-dir {LAKE} dbt --select 'price_ranges marts'",
    )
    monitor = BashOperator(
        task_id="monitor",
        bash_command=f"{RUN} pricerange.cli monitor --lake-dir {LAKE} --scoring-date {SCORING_DATE} --output-dir {LAKE}/monitoring",
    )
    fetch >> ingest >> dbt_staging >> score >> release_actuals >> dbt_marts >> monitor
