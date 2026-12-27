# Simulación de monitoreo (SIMULADA)

> **Todo lo de este informe es simulado.** Los lotes salen de la partición de producción simulada (10% de los datos, que no se usó
> para entrenar ni elegir nada). Una de las semanas lleva una **falla inyectada a propósito**: el tamaño del lote llega en metros
> cuadrados en lugar de pies cuadrados. Los precios reales son las etiquetas verdaderas de esos inmuebles, liberadas con rezago.
> No dice nada sobre deriva real: muestra qué alerta se dispara y qué acción se toma.

Se puntuaron 1110 registros de 999 inmuebles distintos; 111 llegaron de nuevo como **inmuebles actualizados** (el mismo `uid` en otro lote). Cada predicción se guarda por `uid`, `scoring_date` y `model_version`.

## 1. Al puntuar cada lote (PSI y CSI)

| Semana | Fecha | ¿Falla inyectada? | Registros | PSI de predicciones | Variables en alerta | Sobre el umbral JS | Alertas | Acción |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-01-05 | no | 250 | 0.007 (ok) | - | - | 0 | ninguna |
| 2 | 2026-01-12 | no | 287 | 0.015 (ok) | - | - | 0 | ninguna |
| 3 | 2026-01-19 | **sí (simulada)** | 287 | 0.406 (alert) | lotSizeSqFt | predicción (0.070 > 0.010), lotSizeSqFt (0.712 > 0.016) | 2 | Detener la gestión con la estimación para ese lote (todo a revisión), revisar la ingesta de la fuente (unidades, columnas, ciudad o tipo nuevos) y reprocesar si fue un error de datos. No reentrenar hasta descartar un error de datos. |
| 4 | 2026-01-26 | no | 286 | 0.010 (ok) | - | - | 0 | ninguna |

## 2. Cuando llegan los precios: early release (al 2026-02-09, 404 precios)

Cada precio se cruza con la **última predicción anterior a la venta** del mismo `uid`.

| Lote (scoring) | Cruzados / puntuados | Acierto | QWK | Costo por 1.000 (con auditoría) | Acierto no revisados | Auditoría (n, acierto) | Estado | Acción |
|---|---|---|---|---|---|---|---|---|
| 2026-01-05 | 141 / 250 | 68.8% | 0.852 | 745 | 76.5% | 4, - | ok | ninguna |
| 2026-01-12 | 151 / 287 | 73.5% | 0.881 | 623 | 78.4% | 2, - | ok | ninguna |
| 2026-01-19 | 90 / 287 | 43.3% | 0.709 | 1511 | 41.9% | 4, - | alert | Congelar la gestión con la estimación, ampliar la revisión y disparar el DAG de reentrenamiento (con aprobación manual antes de promover el modelo). |
| 2026-01-26 | 22 / 286 | 45.5% | 0.759 | 773 | 64.3% | 1, - | insufficient | Pocos precios cruzados todavía: esperar más ventas antes de decidir. |

## 2. Cuando llegan los precios: full release (al 2026-03-30, 999 precios)

Cada precio se cruza con la **última predicción anterior a la venta** del mismo `uid`.

| Lote (scoring) | Cruzados / puntuados | Acierto | QWK | Costo por 1.000 (con auditoría) | Acierto no revisados | Auditoría (n, acierto) | Estado | Acción |
|---|---|---|---|---|---|---|---|---|
| 2026-01-05 | 184 / 250 | 70.1% | 0.870 | 696 | 77.0% | 5, - | ok | ninguna |
| 2026-01-12 | 261 / 287 | 67.4% | 0.866 | 697 | 75.1% | 6, - | ok | ninguna |
| 2026-01-19 | 273 / 287 | 40.3% | 0.691 | 1440 | 39.8% | 9, - | alert | Congelar la gestión con la estimación, ampliar la revisión y disparar el DAG de reentrenamiento (con aprobación manual antes de promover el modelo). |
| 2026-01-26 | 281 / 286 | 61.2% | 0.860 | 826 | 64.3% | 10, - | ok | ninguna |

## 3. Muestra de auditoría, todos los lotes juntos

Con los 999 precios cruzados: acierto global 58.8%; acierto de los no revisados 62.9%; acierto de la **muestra de auditoría** (30 inmuebles al azar entre los no revisados) 56.7%. Con tan pocos inmuebles el intervalo es amplio: la muestra sirve para vigilar la tendencia, no para una cifra puntual.

## Cómo leerlo

- PSI y CSI avisan **al puntuar**, sin esperar el precio: son la señal temprana. En la semana con la falla se disparan; en las demás no.
- Jensen-Shannon es una segunda señal: su umbral sale de lotes del mismo tamaño tomados del entrenamiento. No cambia la acción.
- El desempeño real llega con semanas de rezago y confirma si la falla costó acierto.
- La muestra de auditoría (5% de los no revisados, al azar) mide el acierto de lo que se gestiona con la estimación sin el sesgo de la revisión; su costo de revisión ya está incluido en el costo por 1.000.
- Los umbrales y las acciones viven en `config/monitoring.yaml`.
