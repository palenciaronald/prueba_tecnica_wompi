# Plan de monitoreo

Comando: `uv run python -m pricerange.cli monitor --predictions <pred.csv> --input <lote.csv> [--actuals <reales.csv>]`.
Escribe `reports/monitoring/<fecha>.json`. Umbrales en `config/monitoring.yaml`.

## Qué se mide
| Señal | Cómo | Cuándo | Umbrales (supuesto) |
|---|---|---|---|
| PSI de predicciones | Distribución de la clase predicha vs. la fuera de fold del entrenamiento (`metadata.json`) | Cada lote | aviso 0,10; alerta 0,25 |
| CSI de variables | PSI por variable de entrada (deciles de entrenamiento; categorías con ≥0,5%) | Cada lote | aviso 0,10; alerta 0,25 |
| Desempeño real | Cruce por `uid` entre predicciones y precios reales; acierto, ±1, error en rangos y kappa por `scoring_date` | Cuando llegan los precios (semanas después) | acierto < 0,55 o kappa < 0,70 |

Lotes de menos de 30 registros se marcan como poco confiables.

## Reglas de actuación
| Condición | Acción | Responsable |
|---|---|---|
| PSI o CSI en aviso, una semana | Anotar y vigilar la siguiente | Ciencia de datos |
| PSI o CSI en alerta | Revisar el lote (cambio de fuente, de ciudad o de tipo de inmueble); si es un cambio legítimo, programar reentrenamiento | Ciencia de datos |
| CSI en alerta durante 2 semanas seguidas | Reentrenar con datos recientes y comparar contra el modelo vigente | Ciencia de datos |
| Acierto o kappa bajo el mínimo en un lote con precios | Alerta de desempeño: congelar la regla de "gestionar con la estimación", ampliar la revisión y reentrenar | Ciencia de datos y negocio |
| Desempeño estable pero el acierto del grupo no revisado ≤ al global | Reajustar la regla de revisión (`reports/decision_framework.md`) | Ciencia de datos |

## Verificación
- Prueba automatizada `tests/test_monitoring.py`: un lote sintético sin cambios no genera alertas; uno alterado (lote ×6, ciudad nueva) genera alerta de CSI.
- Prueba manual con 500 inmuebles reales alterados (lote ×5 y calificación escolar fija en 2,5): alerta de PSI de predicciones (0,313),
  de CSI de `lotSizeSqFt` (6,704) y de `avgSchoolRating` (9,171). Ese lote se construyó a partir de datos de entrenamiento: con un lote de entrenamiento
  sin alterar el PSI fue 0,001 y no hubo alertas, como se esperaba.

## Límites
- No hay fecha en los datos: no se puede estimar la frecuencia real de la deriva.
- Los umbrales de PSI y CSI son los habituales de la práctica (0,10 y 0,25), no se calibraron con datos propios.
- Con precios reales con semanas de rezago, la alerta de desempeño llega tarde; PSI y CSI son la señal temprana.
