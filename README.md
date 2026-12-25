# Clasificación del rango de precio de inmuebles (`priceRange`)

## 1. Descripción general del problema y de la solución

Una plataforma inmobiliaria recibe cada semana un lote de inmuebles nuevos o actualizados y necesita estimar su rango de precio
de venta. Con la estimación, los equipos de análisis y de negocio deciden a qué inmuebles dedicarles una revisión detallada. El
precio real llega semanas después.

El objetivo `priceRange` tiene 5 rangos ordenados (`0-250000` < `250000-350000` < `350000-450000` < `450000-650000` < `650000+`),
así que se trata como clasificación ordinal: la métrica principal es el kappa cuadrático y se reportan también el acierto,
el acierto a ±1 rango, el error medio en rangos y el recall por rango.

**Solución.** Un torneo de 14 modelos candidatos, con y sin texto, con los mismos 5 folds (ver `notebooks/04_model_tournament.ipynb`).
El modelo elegido fue **LightGBM como regresión sobre el rango, redondeada** (`lgbm_rounded`), sin texto. Sus resultados:

| Métrica | Validación cruzada (5 folds, 80%) | Test (20%, usado una vez) |
|---|---|---|
| Kappa cuadrático | 0,827 | 0,850 |
| Acierto | 62,1% | 64,1% |
| Acierto ±1 rango | 95,8% | 96,8% |
| Error medio en rangos | 0,427 | 0,395 |

La salida de la inferencia incluye `uid`, la clase predicha, probabilidades por rango, confianza y una marca de revisión detallada.
Los resultados, la calibración y las limitaciones están en `notebooks/05_evaluation.ipynb` y `reports/`.

## 2. Entorno de ejecución

- Python 3.12 y [`uv`](https://docs.astral.sh/uv/) como gestor de dependencias (`pyproject.toml` y `uv.lock`).
- Crear el entorno desde un clon nuevo:

```bash
uv sync
```

Para abrir los notebooks: `uv run python -m ipykernel install --user --name pricerange` y seleccionar ese kernel.

## 3. Cómo entrenar el modelo

Ver la sección 5 para ubicar el CSV. Luego, un solo comando va del dato crudo al artefacto:

```bash
uv run python -m pricerange.cli train --data data/raw/challenge_train.csv
```

Genera `models/model.joblib` (pipeline completo: features y modelo) y `models/metadata.json` (versión, fecha, semilla 42,
commit, parámetros, variables, métricas de validación cruzada y distribuciones de referencia para el monitoreo). Tarda unos
20 segundos en un portátil. Los parámetros viven en `config/` (no en el código); `config/selected_model.yaml` guarda el modelo
elegido por el torneo.

Para medir el modelo sobre el 20% de test apartado (partición estratificada, semilla 42):

```bash
uv run python -m pricerange.cli evaluate --data data/raw/challenge_train.csv
```

## 4. Cómo generar inferencias

El CSV de entrada tiene el mismo esquema que `challenge_train.csv` sin la columna `priceRange`:

```bash
uv run python -m pricerange.cli predict --input ruta/entrada.csv --output ruta/salida.csv
```

La salida tiene `uid` y `priceRange` (clase predicha) en las dos primeras columnas, más `p_0..p_4`, `confidence`, `needs_review`,
`model_version` y `scoring_date`. Si falta una columna requerida, hay `uid` repetidos o nulos, o una columna numérica trae texto,
el comando termina con código distinto de cero, nombra el problema y no escribe la salida. Un lote de 10.000 inmuebles se predice en
unos 2 segundos (medido al ejecutar el comando completo, incluido el arranque).

Otros comandos: `monitor` (PSI, CSI y desempeño cuando llegan los precios reales) y la interfaz web:
`uv run streamlit run app/streamlit_app.py`.

## 5. Ubicación de `challenge_train.csv`

Colocar el archivo en **`data/raw/challenge_train.csv`**. No está incluido en el repositorio (`.gitignore` excluye `data/raw/*` y los CSV).

## 6. Declaración de uso de IA generativa

| Herramienta | Tipo de uso | Flujo de trabajo |
|---|---|---|
| Claude Code | Generación inicial de código y boilerplate, revisión, ayuda conceptual y redacción de documentos | Se definió la constitución, la especificación y el plan con Spec Kit; el asistente propuso y escribió código y documentos por tareas (`specs/001-pricerange-pipeline/tasks.md`). El autor revisó las decisiones. |
| Kiro CLI | Ejecución de las tareas de implementación, notebooks, pruebas e informes | Se ejecutó la iteración 1 siguiendo `tasks.md`, con commits locales por fase, pruebas automatizadas y notebooks ejecutados. Cada cifra de los informes sale de una ejecución. |

Los resultados numéricos provienen de código ejecutado en este repositorio; el autor es responsable de revisarlos.

## 7. Limitaciones y retos encontrados

- No hay fecha en los datos: el split es estratificado y no temporal, así que no se puede medir degradación en el tiempo.
- El 99% de los registros es de Austin y el 94% son casas unifamiliares. Para otras ciudades o tipos hay muy pocos casos y el modelo no
  generaliza; sus métricas por segmento no son concluyentes.
- El recall por rango es desigual: 0,58 en `0-250000` y 0,74 en `650000+` (test). Los extremos se acercan al centro.
- Las diferencias entre LightGBM, XGBoost y CatBoost son del orden del ruido entre folds. El afinado de hiperparámetros usó los
  mismos folds con que se reporta la validación, por lo que es algo optimista.
- Las probabilidades del modelo elegido están subestimadas (ECE 0,107 en test): sirven para ordenar, no como probabilidad literal.
- La regla de revisión por confianza no cumplió el criterio SC-004 en la primera iteración (los inmuebles no revisados acertaron
  63,3% frente a 64,1% global). La regla vigente se rediseñó con predicciones fuera de fold (no revisados 67,7% vs 62,1%) y falta
  confirmarla con precios reales. Ver `reports/05_evaluation.md` y `reports/decision_framework.md`.
- Los costos del error y la capacidad de revisión (30%) son supuestos, no datos.

## 8. Próximos pasos

- Validar con negocio los costos del error y la capacidad de revisión.
- Capturar el precio exacto de venta en lugar de un rango: permitiría una regresión directa y mejores umbrales.
- Reentrenar con el 100% de los datos cuando haya más fecha de corte, y validar con un split temporal.
- Desplegar la publicación de artefactos (plantilla en `infra/`, requiere aprobación) y el monitoreo semanal.
- Revisar la calibración (por ejemplo, isotónica) y una señal de incertidumbre mejor para decidir qué revisar.
