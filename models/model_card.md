# Ficha del modelo `pricerange`

| | |
|---|---|
| Versión | 0.1.0-20261226 (registro: versión 1, alias `champion`) |
| Fecha de entrenamiento | 2026-12-26 · commit `07d0050` (con cambios sin confirmar) · semilla 42 |
| Modelo | `catboost_ordinal` sin texto: clasificación ordinal (Frank y Hall) con árboles de boosting, parámetros por defecto de la librería |
| Calibración | Temperatura 1.150, aprendida con predicciones fuera de fold |
| Variables | 50 (grupos base, ratios, geo, categories, signals); `uid` no es predictor |

## Para qué sirve
Estimar el rango de precio de venta de un inmueble (5 rangos ordenados) y decidir si basta con la estimación o conviene una revisión detallada, con una capacidad
de revisión del 30% del lote. **No fija el precio**: apoya al analista.

## Datos
7,992 inmuebles de desarrollo, casi todos de Austin (99%) y casas unifamiliares (94%). No hay fechas: la validación es estratificada, no temporal.

## Desempeño
| Métrica | Validación cruzada (5 folds) | Prueba (10%, no limpia) |
|---|---|---|
| Kappa cuadrático | 0.827 | 0.834 (IC 95% 0.807 a 0.861) |
| Acierto | 0.638 | 0.644 |
| Acierto a ±1 rango | 0.953 | 0.965 |
| Error medio en rangos | 0.418 | 0.404 |
| ECE (calibración) | 0.020 | 0.028 |
| Costo por 1.000 inmuebles | 825 | 759 |

Revisar todo cuesta 1000 por 1.000. La prueba **no es limpia**: esas filas ya se habían observado en una exploración inicial; no se usó para elegir nada.

## Costos supuestos (no son datos)
Revisar un inmueble: 1.0. Aceptar una estimación equivocada por 1 rango: 2.0; por 2 o más: 8.0. Se asume que la revisión
deja el rango correcto. Unidades relativas en `config/business.yaml`; hay que validarlas con negocio.

## Límites
- Pocos casos fuera de Austin y de casas unifamiliares: no generaliza a otras ciudades o tipos.
- El recall por rango es desigual: los rangos de los extremos se confunden con los vecinos.
- Las probabilidades están calibradas en promedio, no por segmento.
- Los precios reales llegan con semanas de rezago: el desempeño solo se mide tarde (ver el monitoreo).

## Uso
`uv run python -m pricerange.cli predict --input entrada.csv --output salida.csv` (no requiere MLflow, dbt ni Airflow).
