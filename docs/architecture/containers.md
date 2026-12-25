# C4 nivel 2: contenedores

Línea punteada: diseñado, no desplegado. Línea continua: previsto para la capa gratuita (S3 y GitHub Actions); sigue sin desplegarse hasta
recibir aprobación.

```mermaid
flowchart TB
  subgraph gh["GitHub"]
    ci["GitHub Actions<br/>pruebas y publicación (OIDC)"]
  end
  subgraph aws["AWS (diseñado)"]
    s3raw[("S3 raw<br/>lotes CSV por ingest_date")]
    sched["EventBridge Scheduler<br/>cada semana"]
    sf["Step Functions<br/>orquesta validar, predecir, registrar"]
    batch["SageMaker Processing<br/>paquete pricerange (predict)"]
    s3models[("S3 models<br/>models/versión/ y config/versión/")]
    s3pred[("S3 predicciones Parquet<br/>scoring_date=/model_version=")]
    glue["Glue Data Catalog<br/>tabla particionada"]
    athena["Athena"]
    mon["Job de monitoreo<br/>PSI, CSI, desempeño"]
    s3act[("S3 reales<br/>uid, rango, fecha de venta")]
    s3rep[("S3 reportes de monitoreo")]
    cw["CloudWatch y SNS<br/>alertas"]
    train["SageMaker Training<br/>reentrenamiento con aprobación"]
  end
  users["BI, análisis y negocio"]
  ci ==>|"sube versión"| s3models
  sched -.-> sf
  sf -.-> batch
  s3raw -.-> batch
  s3models -.-> batch
  batch -.-> s3pred
  s3pred -.-> glue
  glue -.-> athena
  athena -.-> users
  s3pred -.-> mon
  s3act -.-> mon
  mon -.-> s3rep
  mon -.-> cw
  cw -.->|"alerta"| train
  train -.->|"nueva versión"| s3models
```

| Contenedor | Tecnología | Estado |
|---|---|---|
| S3 models | S3 privado, versionado, cifrado | Plantilla en `infra/`, sin desplegar |
| GitHub Actions | Workflows `ci.yml` y `deploy.yml` | En el repositorio |
| Resto | Servicios administrados de AWS | Diseñado |

Predicciones: Parquet particionado por `scoring_date` y `model_version`, con columnas `uid`, clase, `p_0..p_4`, confianza y marca de revisión.
La partición evita escanear lotes antiguos en Athena y deja trazable qué versión produjo cada predicción.
