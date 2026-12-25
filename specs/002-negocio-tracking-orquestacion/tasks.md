# Tasks 002

Marca [X] al terminar. Un commit local por fase. Cada fase cierra con tests y lint en verde y con sus
notebooks ejecutados de principio a fin, sin filas crudas, con hallazgo e implicación en cada sección.
Antes de cada notebook, lee su equivalente en `docs/enunciado/referencia_lab/notebooks/`.

## Fase 0: base sana
- [X] T001 Commit inicial: `specs/002-*`, `.specify/feature.json` y el notebook 02 ya ampliado.
- [X] T002 Parámetros en `config/model.yaml`; metadata guarda los efectivos.
  - [X] T002.1 Sacar hiperparámetros y semilla de `modeling/registry.py`.
  - [X] T002.2 Lista de columnas en una sola fuente (`config/data.yaml`).
- [X] T003 Validar `hasSpa` y CSV vacío sin traceback; tests.
- [X] T004 Renombrar el proyecto en `pyproject.toml` a `pricerange` y regenerar `uv.lock`.
- [X] T005 Partición 80/10/10 (FR-116) en `data/split.py`, con tests de que no hay solapamiento y de que el
  80% es el mismo de antes.

## Fase 1: caso de negocio (`01_caso_negocio`)
- [X] T006 `config/business.yaml` y `decision/cost.py` (FR-101, FR-102), con casos calculados a mano.
- [X] T007 Notebook 01: la pregunta, matriz de costos, contra qué nos comparamos, cómo se medirá el éxito
  (costo principal; kappa y recall de control), riesgos y entregable. Quitar la regla vieja.

## Fase 2: datos
- [X] T008 `02_eda`: conservar lo ampliado; agregar decisiones que salen del EDA (tabla hallazgo, decisión, dónde se aplica).
- [X] T009 `03_preprocesamiento`: calidad, valores imposibles, enmascarado, qué queda vacío, partición, folds
  (explicar para qué sirven) y pruebas automáticas.
- [X] T010 `04_features` (FR-115).
  - [X] T010.1 Balance de variables, contado desde el código.
  - [X] T010.2 Tabla enumerada de variables nuevas.
  - [X] T010.3 Experimento con y sin cada grupo y variable dudosa, mismos folds, con variación.
  - [X] T010.4 Precio de vecinos ajustado por fold, con test de no fuga.
  - [X] T010.5 Decisión: qué se queda y por qué; actualizar `features/builder.py`.

## Fase 3: torneo (`05_torneo`)
- [X] T011 Grupo de dependencias `tracking`, `tracking/mlflow_utils.py`, `tracking/README.md`; ignorar `mlflow.db`; test con base temporal.
- [X] T012 Notebook 05: baselines y candidatos con parámetros por defecto (FR-113), registrados en MLflow.
  Secciones: correr, leer, métricas técnicas, ¿coincide con el negocio?, ¿la diferencia es real?, cuánto vale
  en costo, decisión de finalistas.

## Fase 4: optimización, validación y registro
- [ ] T013 `06_optimizacion`: finalistas, Optuna sobre el costo, ensayos anidados en MLflow, importancia de
  parámetros y comprobación honesta contra los valores por defecto, con intervalo.
- [ ] T014 `07_validacion_interpretacion`: calibración, decisiones congeladas en JSON antes del test, abrir el
  test (10%) una vez, intervalo, errores y carga de revisión, sensibilidad a costos, SHAP con sus límites.
  Declarar que esas filas ya se vieron en la iteración 1.
- [ ] T015 `08_registro_modelo`: alias `champion`, ida y vuelta, `tracking/champion.json`.
- [ ] T016 `09_inferencia`: exportar, esquema de entrada, rechazar imposibles, ficha `models/model_card.md`.
- [ ] T017 `predict`, Streamlit (desplegables para ciudad y tipo) y `decision_framework.md` con la regla vigente.
- [ ] T018 Borrar los notebooks con nombre viejo y actualizar enlaces.

## Fase 5: orquestación
- [ ] T019 `pipeline/dbt`: staging sobre `lake/raw` con pruebas de calidad.
- [ ] T020 Predicción escribe Parquet en `lake/predictions`; marts dbt con predicción, revisión y precio real.
- [ ] T021 `pipeline/dags/score_weekly.py` usando la producción simulada como lote, y `retrain.py` con aprobación manual.
- [ ] T022 `airflow dags test` en entorno propio; si no se puede, decirlo sin darlo por probado.
- [ ] T023 Diagramas C4 y PDF de una página (corregir tamaño de lote y flechas cruzadas).

## Fase 6: relato
- [ ] T024 Informe técnico con figuras, costo de negocio y tabla de acciones.
- [ ] T025 Máximo 5 láminas, una idea y una figura cada una; revisar el PDF como imagen.
- [ ] T026 README: métrica, tracking, DAG, notebooks y declaración de IA exacta (Claude Code: exploración,
  specs, revisión y EDA ampliado; Kiro: implementación). No afirmar revisión del autor.
- [ ] T027 Clon limpio, análisis de consistencia y `reports/iteration_2.md`.

## Fase 7: cierre de brechas (pedidas por el autor)
- [ ] T028 `notebooks/00_resumen.ipynb`: reúne en UN notebook la experimentación, la evaluación y la selección del modelo y de
  sus hiperparámetros (lo que pide el enunciado). Se lee solo, ejecutado, con enlaces a los notebooks 01 a 09.
- [ ] T029 README: sección "cómo revisar esto en 5 minutos". Entrenar y predecir funcionan sin MLflow, dbt ni Airflow (con prueba).
- [ ] T030 Simulación de monitoreo con la producción simulada: un lote normal y otro con deriva inyectada y rotulada como simulada,
  precios reales con rezago; mostrar qué alerta se dispara y qué acción se toma.
- [ ] T031 Muestra de auditoría: un porcentaje aleatorio configurable (5%) de los no revisados va a revisión para medir el desempeño
  sin sesgo; su costo entra en la métrica. Con test.
- [ ] T032 Inmuebles actualizados: el mismo `uid` puede llegar en varios lotes. Guardar por `uid`, `scoring_date` y `model_version`; al
  llegar el precio, cruzar con la última predicción anterior a la venta. Con test.
