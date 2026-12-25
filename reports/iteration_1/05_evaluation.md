> **Histórico de la iteración 1.** Este documento describe esa iteración y sus cifras no están vigentes. El trabajo actual está en `notebooks/07_validacion_interpretacion.ipynb`.

# Fase 5. Evaluación final y negocio

**Notebook:** `notebooks/05_evaluation.ipynb` (ejecutado). El test (1.998 registros) se usó una sola vez.
Modelo: `lgbm_rounded|none`, parámetros por defecto, ajustado en los 7.992 registros de entrenamiento.

## Validación cruzada vs test
| Métrica | CV (5 folds) | Test |
|---|---|---|
| Kappa cuadrático | 0,8270 | 0,8495 |
| Acierto | 0,6209 | 0,6406 |
| Acierto ±1 rango | 0,9581 | 0,9680 |
| Error medio en rangos | 0,4274 | 0,3949 |
| F1 macro | 0,6283 | 0,6518 |
| RPS | 0,0807 | 0,0751 |
| ECE | 0,0883 | 0,1070 |

Diferencia de QWK: +0,0225 (SC-003 cumplido, < 0,03). Recall por rango en test: 0,578 / 0,645 / 0,639 / 0,596 / 0,736.

## Hallazgos
- Distancia del error en test: 0 rangos 64,1%; 1 rango 32,7%; 2 o más 3,3%.
- `0-250000` se sobrestima (42,2%); `650000+` se subestima (26,4%).
- Segmentos: Single Family acierto 0,644 / QWK 0,853; otros tipos (105) 0,571 / 0,769; lote medio el más débil (0,591 / 0,764).
- Calibración: el modelo está subconfiado (ECE test 0,107). La confianza ordena el acierto pero no es una probabilidad literal.
- SHAP: `school_x_bath` 0,374 y `dist_center_km` 0,324 dominan.

## Resultado desfavorable: SC-004 no se cumple
Regla: revisar todos los predichos `650000+` y completar hasta 30% con la menor confianza (umbral 0,466, derivado de predicciones
fuera de fold, guardado en `config/decision.yaml`). En test, el 29,8% queda en revisión. Los no revisados aciertan 0,633, por
debajo del 0,641 global. Fuera de fold ya ocurría lo mismo (0,605 vs 0,621). Los no revisados quedan a ±1 rango en 0,971.

## Estado: REVISAR
Siguiente paso: rediseñar la regla de revisión usando solo predicciones fuera de fold (T025), sin volver a usar el test.
