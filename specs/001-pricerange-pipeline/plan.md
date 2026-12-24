# Implementation Plan: priceRange de punta a punta

**Branch**: `feature/ronald` | **Spec**: [spec.md](spec.md) | **Fecha límite**: 2026-12-29

## Summary
Clasificación ordinal en 5 rangos. Torneo reproducible, inferencia única para CLI e interfaz,
marco de revisión por confianza, monitoreo y publicación de artefactos a S3.

## Technical Context
- **Lenguaje**: Python 3.12 con `uv` (dependencias ya en `pyproject.toml` y `uv.lock`).
- **Librerías**: pandas, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna, SHAP, Streamlit, PyYAML.
- **Almacenamiento**: archivos locales; en la nube S3. **Tests**: pytest y ruff.
- **Meta**: SC-002 y SC-006 de la spec. **Escala**: ~10.000 filas; lote semanal.

## Constitution Check
I niveles: las tareas van por nivel. II leakage: test aislado y transformaciones en pipeline.
III ordinal: métricas de distancia y baselines. IV: un comando y metadata. V: `config/` y un solo
`predict`. VI: C4, OIDC, nada se crea en la nube sin aprobación. VII: negocio y literatura. **Pasa.**

## Project Structure
```text
config/            data.yaml, model.yaml, decision.yaml, monitoring.yaml
src/pricerange/    data/ features/ modeling/ evaluation/ decision/ monitoring/  predict.py cli.py
app/               streamlit_app.py
notebooks/         01_business, 02_data_understanding, 03_data_preparation,
                   04_model_tournament, 05_evaluation   (.ipynb ejecutados)
models/            model.joblib, metadata.json
reports/           un .md por fase, technical_report.md, slides
docs/architecture/ context, containers, components; system_batch.pdf (1 página)
docs/literature.md
infra/             cloudformation.yaml (bucket, rol OIDC, presupuesto)
.github/workflows/ ci.yml, deploy.yml
tests/
```
Dependencias en un solo sentido: data → features → modeling → evaluation → decision/monitoring.

Comandos: `uv run python -m pricerange.cli {train,predict,evaluate,monitor}`.
Los notebooks importan de `src/pricerange`; no duplican lógica.
