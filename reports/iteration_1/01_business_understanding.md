> **Histórico de la iteración 1.** Este documento describe esa iteración y sus cifras no están vigentes. El trabajo actual está en `notebooks/01_caso_negocio.ipynb`.

# Fase 1. Entendimiento del negocio

**Notebook:** `notebooks/01_business.ipynb` (ejecutado). Cifras sobre el 80% de entrenamiento (7.992 registros).

## Decisión que se apoya
Cada semana llega un lote de inmuebles. La estimación del rango de precio decide cuáles pasan a revisión
detallada y cuáles se gestionan con la estimación. El precio real llega con semanas de rezago.

## Usuarios
Equipos de análisis y de negocio (decisión de revisión); BI (reportes sobre las predicciones).

## Objetivo y piso de referencia
Cinco rangos ordenados. Clase mayoritaria `250000-350000`: 23,6%; menos frecuente `0-250000`: 12,5%.
Un modelo que siempre predice la mayoritaria acierta 23,6%.

## Métrica
Principal: kappa cuadrático (castiga la distancia). Desempates: error medio en rangos y RPS.
Complementarias: acierto, acierto ±1, F1 macro, recall por rango, calibración.

## Supuestos (no son datos)
- Sobrestimar y subestimar cuestan igual; el costo crece con la distancia en rangos (matriz |i-j|).
- Capacidad de revisión: 30% del lote, primero `650000+`, luego menor confianza.
- Sin fecha en los datos: el split es estratificado, no temporal.
- Los costos reales no se han validado con negocio.

## Estado: GO
Riesgos: costos supuestos; el desempeño real se verá solo cuando lleguen los precios.
Siguiente fase: entendimiento de los datos.
