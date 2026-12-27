# Clasificación del rango de precio de inmuebles (`priceRange`)

> **Documentos.** Este README es la guía para ejecutar y revisar. El detalle completo (metodología, resultados, errores, impacto en el
> negocio, arquitectura y monitoreo) está en el [reporte técnico](reports/technical_report.pdf). La versión para negocio está en la
> [presentación](reports/slides.pdf).
>
> **Aplicación en línea:** <https://precioinmuebles.streamlit.app/>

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

| Por cada 1.000 inmuebles (validación) | Revisar | Equivocarse | Total | Ahorro frente a revisar al azar |
|---|---|---|---|---|
| Revisar el 30% al azar | 300 | 704 | 1.004 | 0 |
| No revisar nada | 0 | 1.006 | 1.006 | −2 |
| **Modelo + revisar el 30%** | **300** | **530** | **830** | **174** |

A modo de ilustración, si una revisión costara $50.000 COP (**supuesto de negocio**), el ahorro serían unos $8,7 millones por lote de 1.000
inmuebles, cerca de $454 millones al año. Es costo de errores evitado, con la misma carga de revisión. Revisar todo (1.000) no es
una alternativa: supera el tope del 30%.

La cifra de 825 aplica el tope del 30% dentro de cada fold y promedia los 5 (es la del torneo); la de 830 aplica el mismo tope una sola
vez sobre todo el 80% de desarrollo (es la de las políticas).

Las filas de prueba ya se habían visto en una exploración inicial. Por eso su cifra se reporta pero no es una estimación limpia, y no se usó para elegir
nada. Más detalle en `reports/technical_report.pdf`, en `reports/decision_framework.md` y en la ficha del modelo, `models/model_card.md`.

### Supuestos

| Supuesto | Valor | Dónde se cambia |
|---|---|---|
| Frecuencia | un lote por semana (volumen de referencia: unos 10.000 inmuebles) | diagrama de arquitectura |
| Llegada del precio real | semanas después de la predicción | |
| Costos | revisar 1; fallar por un rango 2; por dos o más 8; igual si se sobrestima o se subestima | `config/business.yaml` |
| Capacidad de revisión | hasta el 30% del lote | `config/business.yaml` |
| La revisión acierta | siempre | `config/business.yaml` |
| Auditoría | 5% de lo no revisado, al azar y adicional a la capacidad | `config/business.yaml` |
| Dinero (ilustración) | $50.000 COP por revisión, 52 lotes de 1.000 al año | `config/business.yaml` |
| Alertas | PSI y CSI 0,10 (aviso) y 0,25 (alerta); acierto mínimo 0,55 y kappa 0,70 | `config/monitoring.yaml` |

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
2. [`reports/technical_report.pdf`](reports/technical_report.pdf): el reporte técnico, con mucho más detalle que este README (fuente en
   `technical_report.tex`; se compila con `cd reports && tectonic technical_report.tex`).
3. `docs/architecture/aws_produccion.pdf`: la arquitectura batch en una página (fuente editable en `aws_produccion.drawio`).
4. `reports/monitoring_simulation.md`: qué alerta suena ante una falla simulada y qué se hace.
5. [`reports/slides.pdf`](reports/slides.pdf): presentación para negocio.

## 2. Entorno de ejecución

- Python 3.12 y [`uv`](https://docs.astral.sh/uv/) como gestor (`pyproject.toml` y `uv.lock`).
- Instalación desde cero:

```bash
git clone https://github.com/palenciaronald/prueba_tecnica_wompi.git
cd prueba_tecnica_wompi
uv sync
```

- En macOS, LightGBM necesita la librería OpenMP (`brew install libomp`). La usan las pruebas y los notebooks del torneo; entrenar y
  predecir con el modelo elegido no la cargan.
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

- `monitor`: PSI, CSI y Jensen-Shannon al puntuar, y desempeño y costo cuando llegan los precios.
- `simulate`: simulación de monitoreo con la producción simulada.
- Interfaz web: `uv run streamlit run app/streamlit_app.py`. Usa la misma función `predict_frame`; ciudad y tipo se eligen en listas.

### La aplicación

En línea en <https://precioinmuebles.streamlit.app/>. Para probarla, usa los archivos de
[`app/archivos_prueba/`](app/archivos_prueba/) (también se descargan desde la barra lateral). Son **sintéticos**: muestran cómo
funciona y no miden el desempeño del modelo.

![Lote de inmuebles](reports/figures/app_lote.png)

![Monitoreo de un lote con falla](reports/figures/app_monitoreo.png)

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

Usé IA generativa a lo largo del proyecto, dentro de un flujo de trabajo propio (*harness*) que estoy construyendo como científico de
datos y de ML.

| Herramienta | Tipo de uso |
|---|---|
| Claude Code | Discusión del problema y del diseño, especificaciones, código, notebooks, informe, presentación, arquitectura y revisión |
| Kiro CLI | Implementación de tareas especificadas: código, pruebas, notebooks e informes |
| Spec Kit | Método de desarrollo guiado por especificaciones |

**Flujo de trabajo**

1. Discuto el problema con el asistente y decido el enfoque.
2. Las decisiones se convierten en especificación, plan y tareas (`specs/`).
3. Las ejecutan agentes separados por fase: negocio, comprensión de datos, preparación, torneo, evaluación y productización.
4. Reviso cada iteración y pido ajustes.

**Arquitectura del harness** (tal como se usó en este repositorio)

```mermaid
flowchart TB
    A["Autor<br/>discute el problema, decide y revisa"] --> B["Método: Spec Kit<br/>constitución → especificación → plan → tareas"]
    C[("Contexto compartido<br/>CLAUDE.md, constitución, specs, memoria")] -.-> B
    C -.-> O
    B --> O["Orquestador<br/>un agente a la vez, con compuerta GO / NO-GO"]
    subgraph F["Agentes por fase"]
        direction LR
        F1[Negocio] --> F2[Datos] --> F3[Preparación] --> F4[Torneo] --> F5[Evaluación] --> F6[Productización]
    end
    O --> F
    F --> K["Controles<br/>pruebas, cifras desde código, referencias verificadas"]
    K --> A
```

Las especificaciones, planes y tareas están en `specs/`. La configuración de los asistentes, los agentes y las plantillas de Spec Kit
es local y no se versiona en este repositorio.

> **Proyecto abierto.** El harness se está construyendo en [spec-kit-ml](https://github.com/palenciaronald/spec-kit-ml): un harness
> agéntico, guiado por especificaciones, para todo el ciclo de vida de ML. Si quieren colaborar en su construcción, son bienvenidos.

**Controles:** las cifras salen de código ejecutado en este repositorio, hay pruebas automatizadas y las referencias se verificaron por
resumen o ficha antes de citarlas. La revisión encontró errores de la IA que se corrigieron; por ejemplo, el torneo se había corrido con
hiperparámetros fijados a mano aunque la documentación decía que eran los de cada librería, y se repitió.

## 7. Limitaciones y retos encontrados

### Retos

| Reto | Cómo se resolvió |
|---|---|
| Algunos anuncios traen el precio escrito en la descripción | Se enmascaran los montos antes de construir variables |
| El enunciado no dice cuánto cuesta equivocarse | Matriz de costos explícita, configurable y con análisis de sensibilidad |
| La respuesta tiene orden y el acierto no lo refleja | Modelo ordinal, kappa cuadrático y costo como métrica principal |
| No hay fechas | Partición estratificada y monitoreo de cambios en producción |
| Una exploración inicial vio las filas de prueba | Se declara, y las decisiones se toman con validación cruzada |
| El rango más barato es el más difícil | Se reporta por segmento y la regla de revisión cubre los casos inciertos |

### Limitaciones

- **La prueba no es limpia.** Esas filas se observaron en una exploración inicial. Su cifra se reporta, pero las decisiones se tomaron con validación
  cruzada y con una reserva interna (notebook 06).
- **La regla de costo no se distingue de la de confianza.** En validación gana por poco (830 contra 855 por 1.000) y en la prueba también
  (759 contra 775), con intervalos que se solapan.
- **Los costos y la capacidad son supuestos.** De 75 escenarios, la regla gana claramente en 30, empata en 25 y pierde en 20 (sobre todo
  si revisar es muy barato o los errores cuestan el doble sin capacidad suficiente).
- **No hay fechas.** La partición no es temporal y la deriva del monitoreo es simulada (rotulada así), no observada.
- **El 99% es de Austin y el 94% son casas unifamiliares.** Otros tipos de inmueble aciertan 0,57 contra 0,64, y el modelo no generaliza a
  otros mercados.
- **Los extremos se confunden con sus vecinos.** El recall del rango más barato es 0,50.
- **Afinar no ayudó.** Optuna no mejoró sobre los parámetros por defecto en inmuebles reservados. El precio de los vecinos tampoco superó
  la variación entre folds.
- **Alcance de lo probado:** las pruebas corren en GitHub Actions; el despliegue en AWS no se ha ejecutado (nada está desplegado) y la
  interfaz solo se ha usado en local.

## 8. Próximos pasos

1. **Discusión y validación con negocio** (lo primero): costo de revisar y de equivocarse, si la matriz debe ser asimétrica y capacidad
   real.
2. **Ingeniería de ML:** desplegar el modelo y sus servicios según la arquitectura (plantilla en `infra/`, diseño en
   `docs/architecture/`) y completar el CI/CD. Las pruebas ya corren en GitHub Actions; falta el despliegue.
3. **Validación del modelo en producción:** piloto en sombra, precios reales, auditoría de lo no revisado y deriva.
4. **Iteraciones con datos nuevos:** reentrenar con fecha de corte, con el precio exacto y el área construida.
