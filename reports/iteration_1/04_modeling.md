> **Histórico de la iteración 1.** Este documento describe esa iteración y sus cifras no están vigentes. El trabajo actual está en `notebooks/05_torneo.ipynb y notebooks/06_optimizacion.ipynb`.

# Fase 4. Torneo de modelos

**Notebook:** `notebooks/04_model_tournament.ipynb` (ejecutado). Mismos 5 folds estratificados sobre el 80% de entrenamiento;
el test no se usó. Resumen completo en `reports/tournament_summary.json`.

## Tabla del torneo (CV, media de 5 folds; sin afinar salvo donde dice +tuned)
| Variante | QWK | ± | Acierto | ±1 rango | Error en rangos | F1 macro |
|---|---|---|---|---|---|---|
| lgbm_rounded\|none+tuned | 0,8309 | 0,0076 | 0,626 | 0,960 | 0,420 | 0,633 |
| lgbm_ordinal\|none+tuned | 0,8276 | 0,0084 | 0,635 | 0,954 | 0,420 | 0,639 |
| **lgbm_rounded\|none (elegido)** | **0,8270** | 0,0030 | 0,621 | 0,958 | 0,427 | 0,628 |
| xgb_ordinal\|none+tuned | 0,8267 | 0,0089 | 0,633 | 0,954 | 0,422 | 0,637 |
| xgb_ordinal\|none | 0,8264 | 0,0090 | 0,636 | 0,953 | 0,420 | 0,641 |
| lgbm_rounded\|svd | 0,8241 | 0,0040 | 0,612 | 0,960 | 0,435 | 0,619 |
| lgbm_ordinal\|none | 0,8236 | 0,0086 | 0,629 | 0,953 | 0,428 | 0,634 |
| catboost_ordinal\|none | 0,8210 | 0,0085 | 0,630 | 0,950 | 0,429 | 0,635 |
| catboost_multinomial\|none | 0,8202 | 0,0072 | 0,624 | 0,949 | 0,436 | 0,628 |
| rf_multinomial\|none | 0,8173 | 0,0134 | 0,626 | 0,948 | 0,436 | 0,629 |
| xgb_multinomial\|none | 0,8154 | 0,0090 | 0,624 | 0,946 | 0,441 | 0,627 |
| lgbm_multinomial\|none | 0,8148 | 0,0117 | 0,623 | 0,946 | 0,443 | 0,628 |
| extratrees_multinomial\|none | 0,8122 | 0,0095 | 0,627 | 0,943 | 0,441 | 0,631 |
| logreg_ordinal\|svd | 0,7994 | 0,0097 | 0,586 | 0,946 | 0,480 | 0,589 |
| logreg_multinomial\|svd | 0,7967 | 0,0090 | 0,585 | 0,943 | 0,485 | 0,585 |
| ridge_rounded\|svd | 0,7846 | 0,0076 | 0,550 | 0,952 | 0,504 | 0,556 |
| baseline_knn_location | 0,7184 | 0,0122 | 0,533 | 0,900 | 0,592 | 0,535 |
| baseline_majority | 0,0000 | 0,0000 | 0,236 | 0,591 | 1,356 | 0,076 |

(Las variantes con texto de los árboles y las demás combinaciones están en el JSON y en el notebook.)

## Hallazgos
- El texto ayuda a los lineales (+0,008 a +0,013 de QWK) y no ayuda a los árboles (-0,002 a -0,011).
- Optuna (16 a 20 intentos por modelo) sube el QWK entre 0,000 y 0,004, dentro de una desviación estándar, con sesgo optimista.
- Ablación sobre el mejor afinado: sin `base` -0,0149; sin `geo` -0,0089; sin `categories` -0,0057; sin `signals` -0,0018;
  sin `ratios` -0,0005.
- Modelo elegido por la regla (el más simple dentro de 1 desviación estándar del mejor): **`lgbm_rounded|none`, parámetros por defecto**.
- Recall por rango en CV: 0,508 / 0,635 / 0,616 / 0,589 / 0,726. ECE 0,090, la peor calibración del grupo.

## Estado: GO
Riesgos: diferencias entre árboles del orden del ruido; probabilidades poco calibradas en el modelo elegido; afinado sobre los
mismos folds. Siguiente fase: evaluación final en test (una sola vez).
