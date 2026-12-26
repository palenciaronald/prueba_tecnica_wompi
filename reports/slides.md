# Presentación (5 láminas, una idea y una figura cada una)

---
## Usar el modelo ahorra un 17% frente a revisar todo
figure: figures/policy_costs.png
- Por 1.000 inmuebles: 530 en errores y 300 en revisión, 830 en total.
- Revisar todo cuesta 1.000: se ahorran 170.
- Ilustración: a $20.000 por revisión, unos $177 millones al año.
- Los costos y esa cifra son supuestos: validar con negocio.

---
## El modelo se eligió por lo que cuesta equivocarse
figure: figures/tournament_cost.png
- 18 modelos, mismos datos, parámetros por defecto.
- Gana CatBoost ordinal: 825 por 1.000; también el mejor en kappa.
- Un LightGBM de regresión costaba 908 con casi el mismo kappa.
- Afinar parámetros no mejoró en datos que la búsqueda no vio.

---
## Acierta el rango exacto 2 de cada 3 veces y casi nunca falla por más de uno
figure: figures/confusion_matrix.png
- Prueba: 64% exacto, 32% a un rango, 4% a dos o más.
- 7 de cada 10 errores grandes caen en la revisión.
- Lo que no se revisa acierta 72%.
- Prueba vista antes de cerrar el modelo: cifra de referencia.

---
## Cuánto revisar depende de lo que cueste revisar
figure: figures/cost_vs_capacity.png
- 10% revisado: 910 por 1.000. 30%: 830. 50%: 794.
- De 75 escenarios: gana en 30, empata en 25, pierde en 20.
- Si revisar es muy barato, conviene revisarlo todo.
- Decisión de negocio: el costo real de revisar y de fallar.

---
## Una falla de datos se detecta el mismo día, sin esperar al precio
figure: figures/monitoring_simulation.png
- Simulación: un lote llega en m² en vez de pies².
- La alarma suena al puntuar ese lote y en ningún otro.
- Semanas después, ese lote acierta 40% contra 61% a 70% de los demás.
- Una muestra al azar del 5% mide lo no revisado; reentrenar pide aprobación.
