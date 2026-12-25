# Presentación (5 diapositivas)

---
## 1. Problema y decisión
- Cada semana llega un lote de inmuebles; hay que estimar su rango de precio (5 rangos ordenados).
- La estimación decide cuáles pasan a revisión detallada y cuáles se gestionan con ella.
- El precio real llega semanas después.
- Métrica principal: kappa cuadrático, porque errar por 4 rangos no es igual que errar por 1.

---
## 2. Datos y método
- 9.990 inmuebles; 99% Austin, 94% casas unifamiliares; sin fecha.
- Montos de precio enmascarados en el texto; `uid` fuera de los predictores; test 20% usado una sola vez.
- Torneo de 14 modelos con los mismos 5 folds; baselines, lineales, árboles, boosting, ordinales.
- Elegido: LightGBM regresión redondeada, sin texto.

---
## 3. Resultados
- Test: QWK 0,850; acierto 64,1%; ±1 rango 96,8%; error medio 0,395 rangos.
- Baselines: mayoritaria 23,6% de acierto; vecinos por ubicación QWK 0,718.
- Los tres mejores árboles empatan dentro del ruido entre folds.
- El texto ayuda a los modelos lineales, no a los árboles.

---
## 4. Qué revisar y qué no
- Regla inicial (650000+ primero): no cumplió (no revisados 63,3% vs 64,1% global).
- Rediseño con datos fuera de fold: menor confianza primero; no revisados 67,7% vs 62,1%.
- Pendiente de confirmar con precios reales. Probabilidades subestimadas (ECE 0,107).

---
## 5. Producción y siguientes pasos
- Batch semanal en AWS: S3, Step Functions, inferencia, Parquet particionado, Athena. Diseñado, no desplegado.
- Monitoreo: PSI y CSI en cada lote; acierto y kappa al llegar los precios.
- Siguientes pasos: capturar el precio exacto, validar costos con negocio, reentrenar con 100% de los datos.
