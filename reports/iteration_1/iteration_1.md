> **Histórico de la iteración 1.** Este documento describe esa iteración y sus cifras no están vigentes. El trabajo actual está en `reports/iteration_2.md`.

# Iteración 1: resumen de resultados

Rama `feature/ronald`, commits locales. Sin push, merge, issues ni recursos en AWS o GitHub. `data/raw/` no se modificó.
Dependencias: no se agregó ninguna con `uv add`.

## 1. Estado por tarea
| Fase | Tareas | Estado | Evidencia |
|---|---|---|---|
| 1 Setup | T001 a T003 | Hecho | `uv sync`, `ruff check` sin errores |
| 2 Fundamentos | T004 a T007 | Hecho | `tests/test_data.py` (17 pruebas) |
| 3 Ciencia de datos | T008 a T016 | Hecho | 5 notebooks ejecutados; informes `reports/01` a `05` |
| 4 Entrenar y predecir | T017 a T024 | Hecho | clon limpio en `/tmp`: `uv sync`, `train`, `predict`, `pytest`, `ruff` OK |
| 5 Decisión | T025, T026 | Hecho | `tests/test_policy.py`, `reports/decision_framework.md` |
| 6 Monitoreo | T027, T028 | Hecho | `tests/test_monitoring.py`, `reports/monitoring_plan.md` |
| 7 Interfaz | T029, T030 | Hecho | `tests/test_parity.py` (incluye `AppTest` de Streamlit) |
| 8 Publicación | T031 a T033 | Hecho en archivos, **no ejecutado** | workflows e infra solo validados como YAML |
| 9 Cierre | T034 a T039 | Hecho | diagramas, literatura, informe, diapositivas, issues |

Pruebas finales: 39 pasan; ruff sin errores.

## 2. Torneo (CV, 5 folds, 80% de entrenamiento; completo en `reports/04_modeling.md`)
| Variante | QWK | Acierto | ±1 | Error en rangos |
|---|---|---|---|---|
| lgbm_rounded\|none+tuned | 0,8309 | 0,626 | 0,960 | 0,420 |
| lgbm_ordinal\|none+tuned | 0,8276 | 0,635 | 0,954 | 0,420 |
| **lgbm_rounded\|none (elegido)** | **0,8270** | 0,621 | 0,958 | 0,427 |
| xgb_ordinal\|none | 0,8264 | 0,636 | 0,953 | 0,420 |
| catboost_ordinal\|none | 0,8210 | 0,630 | 0,950 | 0,429 |
| rf_multinomial\|none | 0,8173 | 0,626 | 0,948 | 0,436 |
| logreg_ordinal\|svd | 0,7994 | 0,586 | 0,946 | 0,480 |
| baseline_knn_location | 0,7184 | 0,533 | 0,900 | 0,592 |
| baseline_majority | 0,0000 | 0,236 | 0,591 | 1,356 |

## 3. Modelo elegido
`lgbm_rounded` sin texto, parámetros por defecto (`config/selected_model.yaml`). Regla: el más simple dentro de una desviación
estándar del mejor (0,8309 ± 0,0076). Los afinados con Optuna no superan ese umbral de forma clara.

## 4. Métricas
| Métrica | CV | Test (una vez, T016) |
|---|---|---|
| Kappa cuadrático | 0,8270 | 0,8495 |
| Acierto | 0,6209 | 0,6406 |
| Acierto ±1 | 0,9581 | 0,9680 |
| Error medio en rangos | 0,4274 | 0,3949 |
| F1 macro | 0,6283 | 0,6518 |
| ECE | 0,0883 | 0,1070 |

Recall por rango en test: 0,578 / 0,645 / 0,639 / 0,596 / 0,736.

## 5. Criterios de éxito
| Criterio | Resultado | Evidencia |
|---|---|---|
| SC-001 clon limpio entrena y predice con el README | **Cumplido** | Clon en `/tmp`: `uv sync`, `train` (CV QWK 0,8270 idéntico), `predict` 500 filas, 28 pruebas y ruff OK (ejecutado antes de añadir monitoreo, interfaz y workflows) |
| SC-002 CV: QWK ≥ 0,78, acierto ≥ 60%, ±1 ≥ 93% | **Cumplido** | 0,827 / 62,1% / 95,8% |
| SC-003 test confirma CV con diferencia de QWK < 0,03 | **Cumplido** | +0,0225 (test mejor que CV) |
| SC-004 no revisados aciertan más que el promedio | **No cumplido en test; cumplido solo fuera de fold** | Regla de T016 en test: 63,3% vs 64,1%. Regla rediseñada fuera de fold: 67,7% vs 62,1%. No se confirmó en test porque este se usó una sola vez |
| SC-005 comando e interfaz coinciden en 100% | **Cumplido** | `tests/test_parity.py` con 120 registros sintéticos |
| SC-006 10.000 inmuebles en < 5 min | **Cumplido** | 1,9 s con el comando completo (lote armado repitiendo filas de entrenamiento) |

## 6. Análisis de consistencia (T039, equivalente de `/speckit-analyze`, hecho a mano y solo lectura)
No se ejecutó la skill; se cruzaron spec, plan, tasks y constitución. Hallazgos:

| # | Severidad | Hallazgo | Acción |
|---|---|---|---|
| 1 | Alta | `pyproject.toml` y `uv.lock` llevan el nombre de una empresa en el nombre del proyecto. La constitución prohíbe nombres internos en el repositorio público | Decisión del autor antes de publicar (renombrar el proyecto) |
| 2 | Media | Principio VI pide predicciones guardadas particionadas por fecha y versión. `predict` escribe un CSV con las columnas `scoring_date` y `model_version`; el Parquet particionado solo está diseñado | Pendiente en `docs/issues.md` |
| 3 | Media | SC-004 no está confirmado en test para la regla vigente | Confirmar con precios reales |
| 4 | Media | No pude abrir el PDF del diagrama como imagen (la lectura se denegó); verifiqué que tiene 1 página, no que el diseño se vea bien | Revisión visual del autor |
| 5 | Baja | Principio V: los hiperparámetros por defecto de cada candidato viven en `modeling/registry.py`; en `config/` están los umbrales, la selección y el modelo elegido | Aceptable por ahora |
| 6 | Baja | Workflows y plantilla CloudFormation no se ejecutaron (solo se parsearon como YAML). Versiones de acciones: por verificar | Verificar en GitHub antes de desplegar |
| 7 | Baja | Referencia Geerts et al. no se pudo abrir: por verificar | Ver `docs/literature.md` |

Sin hallazgos contra los Principios I a IV. Cobertura: todos los FR-001 a FR-014 tienen tarea; FR-011 y FR-012 con las reservas 4 y 6.

## 7. Supuestos
- Costo del error simétrico y creciente con la distancia; capacidad de revisión 30%; precio real con rezago de 4 a 8 semanas.
- Umbrales de PSI y CSI de 0,10 y 0,25 (uso habitual, sin fuente citada).
- Split estratificado, no temporal, porque no hay fecha.

## 8. Problemas y desviaciones del proceso
- La regla de revisión de T016 falló SC-004. Se rediseñó con predicciones fuera de fold y sin volver a medir en test.
- `evaluate` recalcula las métricas del test con el modelo ya fijado (mismo 0,8495) y las guarda en `metadata.json`. No se ajustó nada con ese resultado.
- La celda de `05_evaluation.ipynb` que escribe `config/decision.yaml` fijó 0,466 (regla inicial); el valor vigente es 0,4913 (regla rediseñada) y se escribió a mano en el config. Si se re-ejecuta el notebook, no lo sobrescribe porque el valor ya no es `null`.
- En `04_model_tournament.ipynb` se eliminaron de las salidas guardadas las advertencias `FutureWarning` de scikit-learn (ruido); las cifras no cambian.
- Los notebooks se construyeron y ejecutaron con un script auxiliar fuera del repositorio y con un kernel registrado en `.venv`; los metadatos del kernel quedaron como `python3`.
- Un commit por fase no se cumplió al pie de la letra: la fase 3 tiene varios commits.
- La interfaz y los workflows no se probaron fuera de local.

## 9. Siguientes pasos
1. Decidir el nombre del proyecto (hallazgo 1) y revisar el PDF del diagrama.
2. Validar costos y capacidad de revisión con negocio; confirmar la regla de revisión con precios reales.
3. Capturar el precio exacto de venta.
4. Escribir predicciones en Parquet particionado y aprobar el despliegue de `infra/`.
5. Reentrenar con el 100% de los datos y validar con fecha de corte.
