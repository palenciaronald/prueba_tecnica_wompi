#!/usr/bin/env bash
# Run a DAG once, in-process, with the Airflow environment of pipeline/.airflow-venv (no scheduler, no web server).
#   pipeline/run_dag.sh score_weekly 2026-01-19 '{"week": 3}'
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$HERE/airflow/home}"
export AIRFLOW__CORE__DAGS_FOLDER="$HERE/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__UNIT_TEST_MODE=True
export AIRFLOW__DAG_PROCESSOR__REFRESH_INTERVAL=0
export PRICERANGE_HOME="$(cd "$HERE/.." && pwd)"
DAG_ID="$1"; shift
exec "$HERE/.airflow-venv/bin/airflow" dags test "$DAG_ID" "$@"
