# Clasificación del rango de precio de inmuebles (`priceRange`)

## 1. Descripción general del problema y de la solución

Una plataforma inmobiliaria recibe cada semana un lote de inmuebles nuevos o actualizados. Para cada uno hay que estimar su rango de
precio de venta, y con esa estimación los equipos de análisis y de negocio deciden a qué inmuebles dedicarles una revisión detallada.
El precio real llega semanas después.

El objetivo `priceRange` tiene 5 rangos ordenados, de `0-250000` a `650000+`. La solución tiene dos partes:

1. **Un modelo** que estima el rango de cada inmueble con probabilidades calibradas. Es CatBoost ordinal (Frank y Hall) con 50 variables
   y los parámetros por defecto de la librería, elegido en un torneo de 18 variantes.
2. **Una regla de revisión.** Se revisa un inmueble cuando el costo esperado de aceptar la estimación supera el costo de revisarlo, hasta
   el 30% del lote. Además, el 5% de los no revisados se audita al azar.

**Métrica principal: el costo por 1.000 inmuebles.** La matriz de costos está en `config/business.yaml` y son **supuestos**: revisar
cuesta 1, fallar por un rango 2 y fallar por dos o más 8. El kappa cuadrático y el recall por rango se reportan como controles.

| Métrica | Validación cruzada (5 folds, 80%) | Prueba (10%, no limpia) |
|---|---|---|
| Costo por 1.000 inmuebles (revisar todo = 1.000) | 825 | 759 |
| Kappa cuadrático | 0,827 | 0,834 (IC 95% 0,807 a 0,861) |
| Acierto | 63,8% | 64,4% |
| Acierto ±1 rango | 95,3% | 96,5% |
| ECE (calibración) | 0,020 | 0,028 |

**Cuánto cuesta equivocarse y cuánto se ahorra**

| Por cada 1.000 inmuebles (validación) | Revisar | Equivocarse | Total | Ahorro frente a revisar todo |
|---|---|---|---|---|
| Revisar todo | 1.000 | 0 | 1.000 | 0 |
| No revisar nada | 0 | 1.006 | 1.006 | −6 |
| **Modelo + revisar el 30%** | **300** | **530** | **830** | **170** |

A modo de ilustración, si una revisión costara $20.000 COP (**cifra inventada**), el ahorro serían unos $3,4 millones por lote de 1.000
inmuebles, cerca de $177 millones al año.

La cifra de 825 aplica el tope del 30% dentro de cada fold y promedia los 5 (es la del torneo); la de 830 aplica el mismo tope una sola
vez sobre todo el 80% de desarrollo (es la de las políticas).

Las filas de prueba ya se habían visto en una exploración inicial. Por eso su cifra se reporta pero no es una estimación limpia, y no se usó para elegir
nada. Más detalle en `reports/technical_report.pdf`, en `reports/decision_framework.md` y en la ficha del modelo, `models/model_card.md`.

### Cómo revisar esto en 5 minutos

Entrenar y predecir **no necesitan** MLflow, dbt ni Airflow. Basta con `uv sync`; `tests/test_minimal_env.py` lo comprueba bloqueando
esos paquetes.

```bash
uv sync                                                                     # 1. entorno (~1 min)
uv run python -m pricerange.cli train --data data/raw/challenge_train.csv   # 2. entrena (~45 s) y deja models/
uv run python -c "import pandas as pd; pd.read_csv('data/raw/challenge_train.csv').drop(columns='priceRange').tail(100).to_csv('/tmp/lote.csv', index=False)"
uv run python -m pricerange.cli predict --input /tmp/lote.csv --output /tmp/pred.csv   # 3. predice
uv run pytest -q                                                            # 4. pruebas
```

El lote de ejemplo solo sirve para ver el formato de la salida: son filas del propio archivo de entrenamiento, así que no mide nada.

Luego, en este orden:

1. `notebooks/00_resumen.ipynb`: experimentación, evaluación y selección del modelo y de sus hiperparámetros en un solo notebook, con
   enlaces a los demás.
2. `reports/technical_report.pdf` (fuente en `technical_report.tex`; se compila con `cd reports && tectonic technical_report.tex`): informe completo, con resultados, costo para el negocio y tabla de acciones.
3. `docs/architecture/aws_produccion.pdf`: la arquitectura batch en una página (fuente editable en `aws_produccion.drawio`).
4. `reports/monitoring_simulation.md`: qué alerta suena ante una falla simulada y qué se hace.

## 2. Entorno de ejecución

- Python 3.12 y [`uv`](https://docs.astral.sh/uv/) como gestor (`pyproject.toml` y `uv.lock`).
- `uv sync` instala lo necesario para entrenar, predecir, la interfaz y las pruebas.
- Los grupos opcionales solo hacen falta para el flujo completo:

| Grupo | Para qué | Instalar |
|---|---|---|
| `tracking` | MLflow local: ensayos, registro y alias `champion` (`tracking/README.md`) | `uv sync --group tracking` |
| `pipeline` | dbt-duckdb y pyarrow: lago local, staging con pruebas de calidad y marts (`pipeline/README.md`) | `uv sync --group pipeline` |
| Airflow | En un entorno propio (`pipeline/.airflow-venv`), porque sus dependencias chocan con las de ML | ver `pipeline/README.md` |

- Notebooks: `uv sync --all-groups` y `uv run python -m ipykernel install --user --name pricerange`; luego se elige ese kernel.

## 3. Cómo entrenar el modelo

Con el CSV en su lugar (sección 5), un solo comando va del dato crudo al artefacto:

```bash
uv run python -m pricerange.cli train --data data/raw/challenge_train.csv
```

El comando hace esto:

- Usa el 80% de desarrollo: partición estratificada con semilla 42; la prueba y la producción simulada no entran.
- Calcula predicciones fuera de fold para calibrar con una temperatura y para medir el costo.
- Escribe `models/model.joblib` (variables + modelo + calibración) y `models/metadata.json`. La metadata guarda versión, fecha, commit,
  semilla, parámetros efectivos, variables, métricas, costo y distribuciones de referencia para el monitoreo.

El comportamiento se cambia sin tocar el código:

| Archivo | Qué controla |
|---|---|
| `config/model.yaml` | Parámetros por defecto, variables (`features.groups` y `features.drop`) y presupuesto de Optuna |
| `config/selected_model.yaml` | Modelo elegido (lo escribe el notebook 06) |
| `config/business.yaml` | Costos y capacidad |
| `config/data.yaml` | Columnas y rangos imposibles |
| `config/monitoring.yaml` | Umbrales y acciones del monitoreo |

Para medir el modelo en el 10% de prueba: `uv run python -m pricerange.cli evaluate`. Solo informa y no modifica el artefacto.

## 4. Cómo generar inferencias

El CSV de entrada tiene el mismo esquema que `challenge_train.csv`, sin `priceRange`:

```bash
uv run python -m pricerange.cli predict --input ruta/entrada.csv --output ruta/salida.csv
```

La salida empieza con `uid` y `priceRange` (clase predicha) y sigue con estas columnas:

- `p_0..p_4`: probabilidades calibradas por rango.
- `confidence`: probabilidad del rango predicho.
- `expected_cost`: costo esperado de aceptar la estimación.
- `needs_review`: si conviene una revisión detallada.
- `audit_sample`: si el inmueble entra en la muestra de auditoría.
- `model_version` y `scoring_date`.

Si el lote tiene un problema, el comando termina con código 2, nombra el problema y no escribe la salida. Esto pasa cuando:

- falta una columna;
- hay `uid` repetidos o nulos;
- una columna numérica trae texto;
- `hasSpa` no es booleano;
- hay valores imposibles (por ejemplo, el año 3000);
- el archivo está vacío.

Un lote de 10.000 inmuebles se predice en unos 2 segundos. Con `--lake-dir lake`, la salida se guarda además en Parquet particionado
por `scoring_date` y `model_version`.

Otros comandos:

- `monitor`: PSI, CSI, y desempeño y costo cuando llegan los precios.
- `simulate`: simulación de monitoreo con la producción simulada.
- Interfaz web: `uv run streamlit run app/streamlit_app.py`. Usa la misma función `predict_frame`; ciudad y tipo se eligen en listas.

**Flujo semanal completo** (opcional): `pipeline/run_dag.sh score_weekly 2026-01-05 --conf '{"week": 1}'` corre ingesta, dbt staging
con pruebas de calidad, predicción, dbt marts y monitoreo. `retrain` espera una aprobación manual. Ver `pipeline/README.md`.

### Los notebooks

| Notebook | Qué responde |
|---|---|
| `00_resumen` | Todo el recorrido en uno: experimentación, evaluación y selección del modelo y sus hiperparámetros |
| `01_caso_negocio` | La pregunta, la matriz de costos y contra qué nos comparamos |
| `02_eda` | Qué hay en los datos y qué decisiones salen de ahí |
| `03_preprocesamiento` | Validación, enmascarado, partición 80/10/10 y folds |
| `04_features` | Qué variables entran y salen, con el efecto medido de cada grupo |
| `05_torneo` | 18 variantes con parámetros por defecto, ordenadas por costo |
| `06_optimizacion` | Optuna sobre los 3 finalistas y la comprobación en inmuebles reservados |
| `07_validacion_interpretacion` | Calibración, decisiones congeladas, prueba abierta una vez, sensibilidad y SHAP |
| `08_registro_modelo` | Registro en MLflow con el alias `champion` |
| `09_inferencia` | Exportación, esquema de entrada, rechazos y ficha del modelo |

## 5. Ubicación de `challenge_train.csv`

Colocar el archivo en **`data/raw/challenge_train.csv`**. No está en el repositorio: `.gitignore` excluye `data/raw/*` y los CSV.

## 6. Declaración de uso de IA generativa

| Herramienta | Tipo de uso | Flujo de trabajo |
|---|---|---|
| Claude Code | Ayuda conceptual, exploración, redacción de especificaciones y revisión | Se usó para explorar el problema; redactar la constitución, las especificaciones, los planes y las tareas con Spec Kit (`specs/001-*`, `specs/002-*`); revisar los resultados; y ampliar el notebook de EDA (`02_eda`). |
| Kiro CLI | Generación de código, notebooks, pruebas e informes | Implementó las tareas de `specs/001-*/tasks.md` y de `specs/002-*/tasks.md`. Hizo un commit local por fase, con pruebas y notebooks ejecutados. Cada cifra de los informes sale de una ejecución. |

Las cifras provienen de código ejecutado en este repositorio. **El autor todavía no ha revisado en detalle** los notebooks ni los informes
más recientes.

## 7. Limitaciones y retos encontrados

- **La prueba no es limpia.** Esas filas se observaron en una exploración inicial. Su cifra se reporta, pero las decisiones se tomaron con validación
  cruzada y con una reserva interna (notebook 06).
- **La regla de costo no se distingue de la de confianza.** En validación gana por poco (830 contra 855 por 1.000) y en la prueba también
  (759 contra 775), con intervalos que se solapan.
- **Los costos y la capacidad son supuestos.** De 75 escenarios, la regla gana claramente en 30, empata en 25 y pierde en 20 (sobre todo
  si revisar es muy barato o los errores cuestan el doble sin capacidad suficiente).
- **No hay fechas.** La partición no es temporal y la deriva del monitoreo es simulada (rotulada así), no observada.
- **El 99% es de Austin y el 94% son casas unifamiliares.** Otros tipos de inmueble aciertan 0,48 contra 0,65, y el modelo no generaliza a
  otros mercados.
- **Los extremos se confunden con sus vecinos.** El recall del rango más barato es 0,48.
- **Afinar no ayudó.** Optuna no mejoró sobre los parámetros por defecto en inmuebles reservados. El precio de los vecinos tampoco superó
  la variación entre folds.
- **Lo que no se probó:** los workflows en GitHub, el despliegue en AWS (nada está desplegado) y la interfaz fuera de local.

## 8. Próximos pasos

1. Validar con negocio los costos, la capacidad y si la matriz debe ser asimétrica.
2. Capturar el precio exacto de venta para una regresión directa.
3. Confirmar la regla con los primeros lotes con precio real y la muestra de auditoría.
4. Reentrenar con el 100% de los datos y con una fecha de corte para validar en el tiempo.
5. Desplegar con aprobación: S3, MWAA y dbt-athena (plantilla en `infra/`; diseño en `docs/architecture/`).
