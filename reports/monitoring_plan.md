# Plan de monitoreo

El precio real llega semanas después de la predicción. Hasta entonces, la señal es la **estabilidad** del lote (PSI y CSI); cuando llegan
los precios, el **desempeño** y el **costo**. Umbrales y acciones en `config/monitoring.yaml`.

```bash
uv run python -m pricerange.cli monitor --lake-dir lake --scoring-date 2026-01-19     # un lote del lago, con todos los precios llegados
uv run python -m pricerange.cli simulate --lake-dir lake                             # simulación completa (ver abajo)
```

## Qué se mide

| Señal | Cómo | Cuándo | Umbrales (supuesto) |
|---|---|---|---|
| PSI de predicciones | Distribución de la clase estimada contra la fuera de fold del entrenamiento | Al puntuar cada lote | aviso 0,10; alerta 0,25 |
| CSI de variables | PSI por variable de entrada (deciles del entrenamiento; categorías con 0,5% o más) | Al puntuar cada lote | aviso 0,10; alerta 0,25 |
| Jensen-Shannon | Divergencia (0 a 1) de cada variable y de las predicciones | Al puntuar cada lote | aviso sobre el ruido simulado para lotes de ese tamaño; no cambia la acción |
| Desempeño real | Precio cruzado con la **última predicción anterior a la venta** del mismo `uid`; acierto, ±1, kappa, costo por 1.000 | Cuando llegan los precios | acierto < 0,55 o kappa < 0,70 |
| Muestra de auditoría | 5% al azar de los no revisados se revisa igual; su acierto es una medida sin sesgo de revisión | Cuando llegan los precios | menos de 20 auditados: no se reporta |

Lotes de menos de 30 inmuebles o de menos de 30 precios cruzados se marcan como poco confiables (`insufficient`), no como alerta.

## Inmuebles actualizados y sesgo de las etiquetas

- El mismo `uid` puede llegar en varios lotes. Cada predicción se guarda por `uid`, `scoring_date` y `model_version`
  (`lake/predictions/scoring_date=/model_version=`), y el precio se cruza con la última predicción **anterior** a la venta
  (`monitoring/joins.py`, `mart_prediction_vs_actual` en dbt; probado en `tests/test_audit_lake.py`).
- Las ventas llegan en tiempos distintos: un corte temprano solo ve las ventas rápidas. El informe dice cuántos precios cruzó cada lote.
- Los inmuebles revisados pueden cambiar de precio por la propia revisión, y los no revisados son los fáciles. Por eso el acierto de
  los no revisados es optimista y la muestra de auditoría es la referencia; su costo de revisión entra en el costo de la política.

## Reglas de actuación

| Condición | Acción | Responsable |
|---|---|---|
| PSI o CSI en aviso | Anotar y vigilar el siguiente lote | Ciencia de datos |
| PSI o CSI en alerta | Ese lote va entero a revisión; revisar la ingesta (unidades, columnas, ciudad o tipo nuevos) y reprocesar si fue un error de datos. No reentrenar hasta descartarlo | Ciencia de datos e ingeniería de datos |
| PSI o CSI en alerta dos semanas seguidas, sin error de datos | Disparar el DAG `retrain` y comparar contra el champion; promover solo con aprobación manual | Ciencia de datos |
| Acierto o kappa bajo el mínimo en un lote con suficientes precios | Congelar la gestión con la estimación, ampliar la revisión y disparar `retrain` | Ciencia de datos y negocio |
| Acierto de la auditoría 10 puntos peor que el de los no revisados | Reajustar la regla de revisión (`reports/decision_framework.md`) | Ciencia de datos |

## Verificación (simulada)

`reports/monitoring_simulation.md` corre cuatro lotes semanales de la producción simulada (999 inmuebles; 111 llegan de nuevo como
actualizados). En la semana 3 se inyecta a propósito una falla rotulada como simulada (el lote llega en m² en lugar de pies²):

- Al puntuar: solo la semana 3 alerta (PSI de predicciones 0,406 y CSI de `lotSizeSqFt` 6,680); las otras tienen PSI de 0,007 a 0,015.
- Con todos los precios: la semana 3 acierta 40,3% contra 61% a 70% de las demás, y su costo por 1.000 sube a 1.440 contra 696 a 826.
- El mismo flujo corre en el DAG `score_weekly` (cuatro corridas con `airflow dags test`, todas en `success`).

Pruebas automáticas: `tests/test_monitoring.py`, `tests/test_audit_lake.py` y `tests/test_pipeline.py`.

## Límites

- No hay fechas en los datos: la deriva es inyectada, no observada; no se puede estimar la frecuencia real de la deriva.
- Los umbrales de PSI y CSI son los habituales de la práctica (0,10 y 0,25), no se calibraron con datos propios.
- Con 5% de auditoría y lotes de unos 250 inmuebles, cada lote audita unos 10: la cifra se lee acumulada, no por semana.
