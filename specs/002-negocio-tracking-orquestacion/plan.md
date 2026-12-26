# Plan 002

## Estructura nueva
```
config/business.yaml           matriz de costos y capacidad
config/model.yaml              parámetros y espacios de búsqueda
src/pricerange/decision/cost.py
src/pricerange/tracking/mlflow_utils.py
tracking/                      README, tabla de corridas, champion.json (mlflow.db no se versiona)
models/model_card.md
notebooks/01_caso_negocio ... 09_inferencia (FR-112)
pipeline/dbt/                  staging y marts (dbt-duckdb; perfil dbt-athena documentado)
pipeline/dags/                 score_weekly.py, retrain.py
```

## Decisiones
- MLflow local con `sqlite:///tracking/mlflow.db`. Un ensayo por corrida anidada; solo el ganador va al registro.
- dbt y MLflow en grupos de dependencias aparte; inferir no los instala.
- Airflow en un entorno propio (suele chocar con las dependencias de ML). El DAG llama comandos, no importa
  lógica. No hay Docker en el equipo.
- En local, la estructura de carpetas imita S3: `lake/raw/ingest_date=`, `lake/predictions/scoring_date=/model_version=`.
  `lake/` no se versiona.

## Constitution check
I: P0 cierra lo obligatorio antes de sumar. II: selección solo con CV; vecinos ajustados por fold.
III: kappa y recall se siguen reportando. IV y V: un comando entrena; una sola inferencia.
VI: nada desplegado. VII: costos declarados como supuestos.
