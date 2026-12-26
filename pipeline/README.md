# Orquestación local: dbt y Airflow

Nada de esto hace falta para entrenar o predecir. Es el flujo semanal completo, en local, con una carpeta `lake/` que imita S3.

```
fetch_batch → ingest → dbt_staging (pruebas de calidad) → score → release_actuals → dbt_marts → monitor
```

## Preparar

```bash
uv sync --group pipeline --group tracking          # dbt-duckdb, pyarrow y MLflow
uv venv pipeline/.airflow-venv --python 3.12       # Airflow en un entorno propio (sus dependencias chocan con las de ML)
uv pip install --python pipeline/.airflow-venv/bin/python "apache-airflow==3.0.6" \
    --constraint pipeline/airflow/constraints-3.0.6-py3.12.txt
AIRFLOW_HOME=pipeline/airflow/home pipeline/.airflow-venv/bin/airflow db migrate
```

## Verlo en el navegador

```bash
pipeline/ui.sh        # http://127.0.0.1:8080, sin usuario ni contraseña (solo escucha en este equipo); Ctrl+C para detener
```

En la interfaz: **Dags** → `score_weekly` → **Trigger**, elegir la semana (1 a 4) y abrir la corrida para ver cada tarea y sus logs.

## Correr por consola

```bash
pipeline/run_dag.sh score_weekly 2026-01-05 --conf '{"week": 1}'
pipeline/run_dag.sh score_weekly 2026-01-19 --conf '{"week": 3}'   # semana con la falla SIMULADA: el monitoreo alerta
pipeline/run_dag.sh retrain 2026-02-02    # espera la aprobación: touch pipeline/approvals/retrain_2026-02-02.approved
```

Las semanas son lotes de la **producción simulada** (10% de los datos que no se usó para entrenar ni elegir). Sin Airflow, el mismo flujo
se puede correr paso a paso con `python -m pricerange.pipeline_tools` y `python -m pricerange.cli` (ver los comandos de cada tarea en
`pipeline/dags/score_weekly.py`).

dbt solo valida (staging) y cura (marts). No calcula variables del modelo: esas viven en `src/pricerange/features` y las comparten el
entrenamiento y la inferencia. El perfil de AWS (`profiles.athena.example.yml`) es un ejemplo y no se usa.
