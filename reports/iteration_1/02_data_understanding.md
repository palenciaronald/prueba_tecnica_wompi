> **Histórico de la iteración 1.** Este documento describe esa iteración y sus cifras no están vigentes. El trabajo actual está en `notebooks/02_eda.ipynb`.

# Fase 2. Entendimiento de los datos

**Notebook:** `notebooks/02_data_understanding.ipynb` (ejecutado, sobre el 80% de entrenamiento: 7.992 registros).

## Hallazgos
- Calidad: sin nulos salvo `description` (4 vacías o nulas), `uid` único, sin duplicados.
- Atípicos: `lotSizeSqFt` máximo 8.581.320 (6 lotes > 1 millón de pies²); 21 inmuebles con más de 6 garajes.
- Señal (Spearman con el rango): `avgSchoolRating` 0,50; `numOfBathrooms` 0,45; `lotSizeSqFt` 0,43;
  `MedianStudentsPerTeacher` 0,41; `numOfBedrooms` 0,37; `longitude` -0,32; `yearBuilt` 0,03.
- Ciudad: 7.916 de 7.992 son `austin`; las otras seis suman 76 registros. Tipo: 94,2% `Single Family`.
- Geografía: el rango medio por celda de 0,05° va de 0,01 a 4,0 (47 celdas con al menos 20 inmuebles).
- Texto: `view`, `luxury|custom` e `investor|fixer` se asocian con el rango.
- Leakage: 4,3% de anuncios con `$` + número y 2,2% con formato `NNNk`. De 117 anuncios con un monto plausible,
  el monto coincide con el rango real en 31,6% y está a lo sumo a un rango en 59,8%. `uid` correlaciona 0,07 con el rango.

## Decisiones
Enmascarar todos los montos; excluir `uid`; agrupar ciudades y tipos raros; log del lote; features geográficas
y de texto dentro del pipeline.

## Estado: GO
Riesgos: casi todo el dato es Austin, así que el modelo no generaliza a otras ciudades; categorías raras con 1 a 5 registros.
Siguiente fase: preparación de datos.
