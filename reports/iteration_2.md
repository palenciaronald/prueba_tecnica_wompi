# Cierre de la iteración 2

Fecha: 2026-12-25. Implementó Kiro CLI (T001–T026 y T028–T032); la verificación (T027) la hizo Claude Code.

## Comprobado en un clon limpio

| Comprobación | Resultado |
|---|---|
| `uv sync`, `pytest`, `ruff` | Pasan |
| Entrenar, predecir y evaluar con los comandos del README | Funcionan |
| Entradas malas (sin columna, `uid` repetido, `hasSpa="yes"`, vacío) | Código 2, sin salida |
| Los 10 notebooks ejecutados desde cero | Sin errores; solo cambian identificadores, fechas y tiempos |
| DAG `score_weekly`, semanas 1 y 3 | Éxito; la semana 3 alerta (PSI 0,468; CSI del lote 6,68) |
| DAG `retrain` con el archivo de aprobación presente | Éxito |
| Archivos versionados: nombres internos, llaves y filas de datos | Ninguno encontrado |

## Corregido

- Un CSV con encabezado y sin filas respondía con un error sobre `hasSpa`.
- El notebook 04 mostraba sus tablas como una sola línea de texto escapado.
- El notebook 03 no explicaba para qué sirven los folds.
- La lámina 1 mostraba la gráfica de validación junto a la cifra de prueba.
- README e informe no explicaban por qué hay dos costos de validación (822 y 817).
- El diagrama de producción usaba otro rezago de etiquetas (4 a 8 semanas; ahora 2 a 6).

## Corrección posterior: parámetros por defecto y valor de negocio

El torneo corría con hiperparámetros puestos a mano (por ejemplo, XGBoost con 300 árboles, tasa 0,05 y profundidad 5), aunque los
documentos decían "por defecto". Se quitaron y se volvió a correr desde el notebook 04: el ganador pasó de XGBoost ordinal (822) a
**CatBoost ordinal (825)**, y la prueba se volvió a abrir. Se añadió el desglose de costo de equivocarse, costo de revisar y ahorro.
La tabla de arriba corresponde a la verificación anterior a este cambio. También se corrigió una prueba de la simulación cuyos datos
sintéticos no hacían depender el precio del tamaño del lote.

## Pendiente

- `docs/architecture/system_batch.pdf` no coincide con `aws_produccion.drawio` (inferencia en ECS o Processing contra Batch
  Transform). Se reemplaza al exportar el diagrama a PDF. `containers.md` y `components.md` se alinean en la misma pasada.
- El adaptador `inference.py` para Batch Transform y el job de features están diseñados, no construidos.
- Revisión del autor de notebooks e informes.
- No se probaron: GitHub Actions en GitHub, el despliegue en AWS ni la interfaz Streamlit a mano.

## Lo que un evaluador puede preguntar

- La ventaja de la regla de costo sobre la de confianza es pequeña (759 contra 775 en la prueba).
- Los costos y la capacidad son supuestos.
- La prueba no es limpia y no hay validación temporal.
