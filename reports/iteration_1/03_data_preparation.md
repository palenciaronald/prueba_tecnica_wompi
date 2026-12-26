> **Histórico de la iteración 1.** Este documento describe esa iteración y sus cifras no están vigentes. El trabajo actual está en `notebooks/03_preprocesamiento.ipynb y notebooks/04_features.ipynb`.

# Fase 3. Preparación de datos

**Notebook:** `notebooks/03_data_preparation.ipynb` (ejecutado). Código en `src/pricerange/data` y `src/pricerange/features`.

## Decisiones
- Partición 80/20 estratificada, semilla 42: 7.992 entrenamiento, 1.998 test (bloqueado hasta la fase 5).
- 5 folds estratificados compartidos por todos los modelos (`make_folds`).
- Enmascarado de montos en `description`: 464 anuncios modificados (5,8%); los 340 con `$` + número quedan en 0. Los 3 `NNNk`
  restantes son tamaños (`10k sq ft`).
- `uid` y `priceRange` excluidos de los predictores.
- `FeatureBuilder` (transformador de scikit-learn): 53 features sin texto, 93 con TF-IDF + SVD (40 componentes).
  Grupos: base 13, ratios 5, geo 16, categorías 8, señales 11. Se ajusta dentro del pipeline, solo con el fold de entrenamiento.
- Mayor Spearman con el rango: `school_x_bath` 0,574; `avgSchoolRating` 0,503.

## Estado: GO
Riesgos: la agrupación de ciudades raras depende del conteo en el fold; el modelo aprende casi solo de Austin.
Siguiente fase: torneo de modelos.
