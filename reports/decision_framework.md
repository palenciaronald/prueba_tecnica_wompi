# Marco de decisión: qué inmuebles revisar

## Decisión
Cada semana, el 30% del lote (capacidad de revisión, **supuesto**) pasa a revisión detallada. El resto se gestiona con la
estimación. Se busca que el grupo no revisado sea más fiable que el promedio (SC-004).

## Qué pasó con la primera regla (T016, test)
Regla inicial: revisar todos los predichos `650000+` y completar con menor confianza (umbral 0,466). En test, los no revisados
acertaron 63,3% frente a 64,1% global: SC-004 no se cumplió. Fuera de fold ocurría lo mismo (60,5% vs 62,1%).
Causa: `650000+` es la clase mejor predicha (acierto 81,9% cuando se predice, fuera de fold); mandarla a revisión retira los casos fáciles.

## Rediseño con predicciones fuera de fold (7.992 registros de entrenamiento; el test no se usó)
Acierto fuera de fold por clase predicha: 0-250000 0,748; 250000-350000 0,594; 350000-450000 0,498; 450000-650000 0,616; 650000+ 0,819.
Acierto global: 0,6209.

Acierto del grupo **no revisado** según la capacidad (`src/pricerange/decision/analysis.py`):

| % en revisión | Menor confianza primero | `650000+` primero, luego menor confianza |
|---|---|---|
| 10% | 0,638 | 0,605 |
| 20% | 0,656 | 0,591 |
| 30% | 0,677 | 0,605 |
| 40% | 0,693 | 0,625 |
| 50% | 0,713 | 0,640 |

Con 30% y menor confianza primero: los no revisados aciertan 0,677 (±1 rango: 0,965; error medio 0,365 rangos) y los revisados 0,490.
Gráfico: `reports/figures/coverage_curve.png`.

## Regla vigente (`config/decision.yaml`, `src/pricerange/decision/policy.py`)
1. Capacidad: 30% del lote (`ceil(0,30 * n)`).
2. Orden: menor confianza primero. Solo se marcan inmuebles con confianza < 0,4913 (percentil 30 fuera de fold).
3. `always_review_classes` queda vacío; negocio puede añadir `650000+` si el valor del inmueble lo justifica, sabiendo que
   baja el acierto del grupo no revisado.

## Estado de SC-004
- Regla de T016 en test: **no cumplida** (0,633 < 0,641).
- Regla rediseñada: **cumplida fuera de fold** (0,677 > 0,621). **No se confirmó en test**, porque el test se usó una sola vez en T016.
  Se confirma con los primeros lotes con precio real (`monitor`).

## Límites
- La confianza ordena el acierto de forma moderada (AUC 0,65 fuera de fold); un meta-modelo de acierto dio 0,66 y no justifica su
  complejidad. La mejora real vendría de capturar el precio exacto.
- Los costos y la capacidad son supuestos; con costo asimétrico (sobrestimar vs subestimar) las prioridades cambian.
- Reglas de actuación ante alertas de monitoreo: `reports/monitoring_plan.md`.
