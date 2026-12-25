# Spec 002: métrica de negocio, tracking de modelos y orquestación

Fecha: 2026-12-25. Parte de: `feature/ronald` (7cab72c). Base: spec 001 y `.specify/memory/constitution.md`.

## Objetivo
Convertir la primera iteración (correcta pero básica) en un producto que decida con criterio de negocio,
deje rastro de cada modelo y corra de punta a punta como se trabaja en la práctica: ingesta, pipeline de ML
y curado.

## Historias, en orden de prioridad
- **P0 Base sana.** Lo que dice el README es cierto, los parámetros viven en `config/` y las entradas malas
  dan un mensaje claro.
- **P1 Métrica de negocio.** Como responsable de la revisión, sé cuánto cuesta cada política y cuáles
  inmuebles revisar.
- **P2 Tracking y registro.** Como científico de datos, comparo ensayos y sé qué modelo está vigente y por qué.
- **P3 Mejor modelo.** Probabilidades calibradas y selección por costo de negocio.
- **P4 Orquestación.** Un DAG corre: ingesta, dbt staging, pipeline de ML, dbt curado y monitoreo.
- **P5 Relato.** Notebooks, informe y láminas con figuras, que respondan qué hacer con cada lote.

## Requisitos
- **FR-101** Costo esperado por 1.000 inmuebles, con matriz de costos en `config/business.yaml`. Valores de
  partida (supuestos, unidades relativas): revisar 1; no revisar y fallar 1 rango 2; fallar 2 o más, 8;
  acertar 0. La matriz completa MUST poder ser asimétrica; por defecto es simétrica.
- **FR-102** Se revisa un inmueble si el costo esperado de aceptar la estimación supera el de revisarlo, con
  tope de capacidad (30%, por costo esperado descendente). Supuesto declarado: la revisión acierta.
- **FR-103** Comparar con "revisar todo", "no revisar nada" y la regla de la iteración 1; mostrar
  sensibilidad a costos y capacidad, e intervalo de confianza (bootstrap).
- **FR-104** Cada ensayo del torneo y de Optuna queda en MLflow local (SQLite) con parámetros efectivos,
  métricas por fold, costo, commit y huella de los datos. Sin filas de datos.
- **FR-105** El modelo final queda en el registro con alias `champion`, firma, métricas y ficha; se exporta a
  `models/model.joblib` y predice igual que el registrado. Inferir MUST NOT requerir MLflow.
- **FR-106** Selección solo con validación cruzada: menor costo, con QWK no inferior al mejor menos 0,01.
- **FR-107** Probar calibración y variables de precio de vecinos, ajustadas dentro de cada fold. Se adoptan
  solo si la mejora supera la variación entre folds.
- **FR-108** DAG de scoring semanal y DAG de reentrenamiento (con aprobación manual antes de promover).
- **FR-109** dbt hace staging con pruebas de calidad y el curado final (predicción, revisión y precio real).
  dbt MUST NOT calcular variables del modelo. La llegada del archivo es un paso previo a dbt.
- **FR-110** Todo corre en local; en AWS queda diseñado (S3, Athena, MWAA) y los diagramas lo distinguen.
- **FR-111** Láminas (máximo 5) y del informe con figuras; lenguaje de negocio, sin texto cortado.

- **FR-112** Notebooks con los nombres y la forma del laboratorio de referencia (`docs/enunciado/referencia_lab/`):
  `01_caso_negocio`, `02_eda`, `03_preprocesamiento`, `04_features`, `05_torneo`, `06_optimizacion`,
  `07_validacion_interpretacion`, `08_registro_modelo`, `09_inferencia`. Se copia la forma, no el dominio.
- **FR-113** El torneo (05) usa parámetros por defecto de cada librería (más la semilla), sin optimizar.
  Pasan a optimización los finalistas (máximo 3), elegidos por costo de negocio, con métricas técnicas al lado.
- **FR-114** La optimización de hiperparámetros ocurre solo en 06, con cada ensayo en MLflow.
- **FR-115** `04_features` presenta el balance (variables que entran, salen y se descartan), una tabla
  enumerada por variable nueva (fórmula, información que agrega, por qué, evidencia, se queda o no) y el
  efecto medido de cada grupo y variable dudosa. Revisar `home_age`, `log_lot` y `kw_priceamt`.
- **FR-116** Partición: desarrollo 80% (sin cambios, validación con 5 folds), test 10% y producción simulada
  10%, ambos tomados del test anterior con semilla 42. La base no tiene fechas: no se llama OOT.
  La producción simulada solo la usan el DAG, el monitoreo y la inferencia.

## Criterios de éxito
- **SC-101** El costo del sistema es menor que el de revisar todo y el de no revisar nada, o se reporta que
  no lo es y con qué costos sí.
- **SC-102** ECE fuera de fold del modelo vigente menor que 0,05.
- **SC-103** Desde `mlflow ui` se reconstruye por qué ganó el modelo.
- **SC-104** Un comando corre el DAG completo en local con un lote de ejemplo.
- **SC-105** Un clon limpio entrena, predice y pasa tests y lint.

## Reglas y límites
- El test ya se observó en la iteración 1. No se usa para elegir nada; su cifra para el nuevo modelo se
  reporta una vez y se declara como no limpia.
- Sin Databricks, sin recursos en la nube, sin datos ni nombres de empresa en el repositorio.
- Esta feature reestructura todos los notebooks (01 a 09). El autor no los edita mientras tanto.
