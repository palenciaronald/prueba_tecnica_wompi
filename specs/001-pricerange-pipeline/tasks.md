# Tasks: priceRange de punta a punta

**Documentos**: spec.md, plan.md, research.md, data-model.md, contracts/cli.md, quickstart.md.
Marcar `[X]` al terminar. Un commit por fase en `feature/ronald`.

## Phase 1: Setup
- [X] T001 Crear paquete `src/pricerange/` según plan.md y hacerlo instalable en `pyproject.toml`
- [X] T002 [P] Crear `config/data.yaml`, `config/model.yaml`, `config/decision.yaml` y `config/monitoring.yaml`
- [X] T003 [P] Configurar pytest y ruff en `pyproject.toml`

## Phase 2: Foundational
- [X] T004 Cargar y validar entrada (data-model.md, Entrada y Objetivo) en `src/pricerange/data/`
- [X] T005 Split 80/20 en `src/pricerange/data/split.py`: `train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)` en el orden del archivo
- [X] T006 [P] Fixtures sintéticos generados en código en `tests/conftest.py` (sin datos reales ni CSV versionados)
- [X] T007 [P] Tests de esquema, enmascarado, `uid` excluido y test aislado en `tests/test_data.py`

## Phase 3: US2 Ciencia de datos (P1; va primero porque define el modelo)
**Prueba**: notebooks ejecutados de principio a fin, con conclusiones, sin filas crudas en las salidas.
- [X] T008 [US2] Agente business-understanding: `notebooks/01_business.ipynb` y `reports/01_business_understanding.md`
- [X] T009 [US2] Agente data-understanding: `notebooks/02_data_understanding.ipynb` (variable respuesta, faltantes, atípicos, geografía, texto, leakage) y `reports/02_data_understanding.md`
- [X] T010 [US2] Features (limpieza, ratios, geográficas, señales y texto) en `src/pricerange/features/`
- [X] T011 [US2] Agente data-preparation: `notebooks/03_data_preparation.ipynb` y `reports/03_data_preparation.md`
- [X] T012 [US2] Métricas de FR-007 en `src/pricerange/evaluation/metrics.py` y sus tests en `tests/test_metrics.py`
- [X] T013 [US2] Torneo en `src/pricerange/modeling/tournament.py`: baselines (mayoritaria, vecinos por ubicación), logística multinomial y ordinal, ridge redondeada, random forest, extra trees, LightGBM, XGBoost, CatBoost, variantes ordinales, con y sin texto; mismos folds
- [X] T014 [US2] Optuna sobre los 3 mejores, intentos y tiempo límite en `config/model.yaml`; ablación de grupos de features
- [X] T015 [US2] Agente modeling-tournament: `notebooks/04_model_tournament.ipynb` y `reports/04_modeling.md` con tabla completa y regla de selección de research.md
- [X] T016 [US2] Agente evaluation-business: test una sola vez, calibración, segmentos, SHAP y error por rango en `notebooks/05_evaluation.ipynb` y `reports/05_evaluation.md`

## Phase 4: US1 Entrenar y predecir (P1) - cierra el nivel 1
- [X] T017 [US1] Entrenamiento y metadata (data-model.md, Metadata) en `src/pricerange/modeling/train.py`
- [X] T018 [US1] `predict_frame` en `src/pricerange/predict.py`
- [X] T019 [US1] CLI según contracts/cli.md en `src/pricerange/cli.py`
- [X] T020 [US1] Test de punta a punta y de errores de esquema en `tests/test_cli.py`
- [X] T021 [US1] Entrenar y guardar `models/model.joblib` (< 50 MB) y `models/metadata.json`
- [X] T022 [US1] `README.md` con las 8 secciones del enunciado y declaración de uso de IA (Claude Code y Kiro, tipo de uso y flujo)
- [X] T023 [US1] Diagrama batch de una página con supuestos en `docs/architecture/system_batch.pdf` (y su fuente)
- [X] T024 [US1] Validar quickstart.md en un clon limpio en un directorio temporal

## Phase 5: US3 Decisión (P2)
- [X] T025 [US3] Regla de revisión (SC-004) en `src/pricerange/decision/policy.py`, `config/decision.yaml` y `tests/test_policy.py`
- [X] T026 [US3] Curva cobertura vs. acierto y marco de actuación en `reports/decision_framework.md`

## Phase 6: US5 Monitoreo (P2)
- [X] T027 [US5] PSI, CSI, alertas y desempeño rezagado en `src/pricerange/monitoring/`, umbrales en `config/monitoring.yaml`
- [X] T028 [US5] Test con lote alterado en `tests/test_monitoring.py` y reglas de acción en `reports/monitoring_plan.md`

## Phase 7: US4 Interfaz (P2)
- [ ] T029 [US4] `app/streamlit_app.py`: CSV o registro nuevo (desplegable), descarga, confianza, revisión y monitoreo; usa `predict_frame`
- [ ] T030 [US4] Test de paridad con el CLI en `tests/test_parity.py`

## Phase 8: US6 Publicación (P3)
- [ ] T031 [US6] `.github/workflows/ci.yml`: uv, ruff y pytest en cada push y PR
- [ ] T032 [US6] `.github/workflows/deploy.yml`: en push a main, OIDC y subida a `s3://$BUCKET/{models,config}/<version>/`; se omite si faltan las variables
- [ ] T033 [US6] `infra/cloudformation.yaml` (bucket privado, proveedor y rol OIDC limitado a main, alerta de presupuesto) e instrucciones en `infra/README.md`; NO desplegar

## Phase 9: Entregables y cierre
- [ ] T034 [P] Diagramas C4 en `docs/architecture/{context,containers,components}.md`, AWS, distinguiendo desplegado de diseñado, con Glue, Athena y predicciones particionadas
- [ ] T035 [P] Revisión de literatura en `docs/literature.md`, solo referencias abiertas y verificadas
- [ ] T036 Informe en `reports/technical_report.md`, con resumen ejecutivo y recomendación de capturar el precio exacto
- [ ] T037 Máximo 5 diapositivas en `reports/slides.md` y su PDF
- [ ] T038 Crear plantilla de issues con las tareas en `docs/issues.md` (no publicarlos en GitHub)
- [ ] T039 Ejecutar `/speckit-analyze` y resumen de resultados en `reports/iteration_1.md`

## Dependencias
Phase 1 → 2 → 3 → 4. Las fases 5 y 6 salen de la 4; la 7 usa 5 y 6; la 8 usa 4; la 9 cierra.
Paralelizables: las marcadas [P]. MVP: fases 1 a 4.
