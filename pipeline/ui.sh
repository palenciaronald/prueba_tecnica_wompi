#!/usr/bin/env bash
# Airflow web interface on http://127.0.0.1:8080 (scheduler + UI), local only, without login.
#   pipeline/ui.sh          (stop with Ctrl+C)
# First install the environment: see pipeline/README.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$HERE/airflow/home}"
export AIRFLOW__CORE__DAGS_FOLDER="$HERE/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=False
# No password: acceptable only because the server listens on this machine (127.0.0.1).
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
export AIRFLOW__API__HOST=127.0.0.1
export PRICERANGE_HOME="$(cd "$HERE/.." && pwd)"
export PATH="$HERE/.airflow-venv/bin:$PATH"
exec airflow standalone
