# C4 nivel 2: contenedores

Borde continuo: existe en el repositorio y corre en local. Borde punteado: solo diseñado en AWS. **No hay nada desplegado en AWS.**
El mapa de una página está en `aws_produccion.pdf` (fuente: `aws_produccion.drawio`).

```mermaid
flowchart TB
  subgraph gh["GitHub"]
    ci["GitHub Actions<br/>pruebas y publicación (OIDC)"]
  end
  subgraph orch["Orquestación: Airflow (local: pipeline/dags; AWS: MWAA)"]
    dagw["DAG score_weekly"]
    dagr["DAG retrain<br/>con aprobación manual"]
  end
  subgraph lake["Lago (local: lake/; AWS: S3)"]
    raw[("raw/ingest_date=")]
    stg[("staging/ Parquet")]
    pred[("predictions/<br/>scoring_date=/model_version=")]
    act[("actuals/release_date=")]
    marts[("marts (DuckDB; AWS: Athena)")]
  end
  dbt["dbt<br/>staging con pruebas de calidad y marts<br/>(dbt-duckdb; AWS: dbt-athena)"]
  ml["pricerange predict<br/>(local; AWS: ECS o SageMaker Processing)"]
  mon["pricerange monitor<br/>PSI, CSI, desempeño, auditoría"]
  reg[("MLflow: seguimiento y registro<br/>alias champion (local SQLite)")]
  users["BI, análisis y negocio"]
  dagw --> raw --> dbt --> stg --> ml --> pred --> dbt --> marts --> users
  act --> dbt
  pred --> mon
  act --> mon
  mon -->|"alerta"| dagr
  dagr --> reg
  reg -->|"models/model.joblib"| ml
  ci --> reg
```

| Contenedor | Local (probado) | AWS (diseñado) |
|---|---|---|
| Orquestación | Airflow 3 en `pipeline/.airflow-venv`, `airflow dags test` | Amazon MWAA |
| Lago | carpeta `lake/` con la misma estructura de particiones | S3 privado y cifrado |
| Transformación | dbt-duckdb (`pipeline/dbt`) | dbt-athena, Glue Data Catalog |
| Inferencia | `pricerange.cli predict` | ECS o SageMaker Processing con el mismo paquete |
| Seguimiento y registro | MLflow con SQLite (`tracking/`) | MLflow en un servidor o SageMaker Model Registry |
| Monitoreo | `pricerange.cli monitor`, informe JSON | el mismo comando, alertas por SNS |
| CI/CD | `ci.yml`, `deploy.yml` (no ejecutados en GitHub) | GitHub Actions con OIDC hacia S3 |

Las predicciones se guardan en Parquet particionado por `scoring_date` y `model_version`: una consulta de una semana no lee las
demás y cada predicción queda atada a la versión que la produjo. Un `uid` puede aparecer en varios lotes; el cruce con el precio usa la
última predicción anterior a la venta.
