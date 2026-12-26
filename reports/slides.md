# Presentación (5 láminas, una idea y una figura cada una)

---
## Revisar el 30% correcto ahorra un 20% frente a revisarlo todo
figure: figures/policy_costs.png
- Cada semana: ¿qué inmuebles se revisan en detalle y cuáles se gestionan con la estimación?
- Se revisa cuando aceptar la estimación costaría más que revisar.
- Por 1.000 inmuebles: 817 en validación (gráfica) y 801 en prueba; revisar todo cuesta 1.000.
- Costos supuestos (revisar = 1; fallar 1 rango = 2; fallar 2 o más = 8): validar con negocio.

---
## El modelo se eligió por lo que cuesta, no por su puntaje técnico
figure: figures/tournament_cost.png
- 18 modelos con los mismos datos y la misma validación.
- Gana XGBoost ordinal: 822 por 1.000.
- El modelo anterior tenía mejor puntaje técnico pero costaba 897.
- Afinar parámetros no mejoró en datos que la búsqueda no vio.

---
## Acierta el rango exacto 2 de cada 3 veces y casi nunca falla por más de uno
figure: figures/confusion_matrix.png
- Prueba: 64% exacto, 32% a un rango, 4% a dos o más.
- Más de la mitad de los errores grandes cae en la revisión.
- Lo que no se revisa acierta 72%.
- Prueba ya vista en la iteración 1: cifra de referencia, no limpia.

---
## Revisar más del 30% casi no ahorra; revisar menos sale caro
figure: figures/cost_vs_capacity.png
- 10% revisado: 919 por 1.000. 30%: 817. 50%: 811.
- La regla gana en 56 de 75 escenarios de costos.
- Si revisar es muy barato, conviene revisarlo todo.
- Decisión de negocio: el costo real de revisar y de fallar.

---
## Una falla de datos se detecta el mismo día, sin esperar al precio
figure: figures/monitoring_simulation.png
- Simulación: un lote llega en m² en vez de pies².
- La alarma suena al puntuar ese lote y en ningún otro.
- Semanas después, ese lote acierta 43% contra 63% a 67% de los demás.
- Una muestra al azar del 5% mide lo no revisado; reentrenar pide aprobación.
