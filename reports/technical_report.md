# Informe técnico: estimación del rango de precio y decisión de revisión

Iteración 2. Cada cifra sale de un notebook ejecutado (`notebooks/00_resumen.ipynb` las reúne) o de `reports/artifacts/`.
Los costos son **supuestos** en unidades relativas (1 = una revisión detallada) y deben validarse con negocio.

## Resumen ejecutivo

Cada semana llega un lote de inmuebles. Para cada uno, el modelo estima su rango de precio (5 rangos ordenados) y una regla decide si
basta con la estimación o conviene una revisión detallada. La regla revisa un inmueble cuando el costo esperado de aceptar la estimación
supera el de revisarlo, hasta el 30% del lote.

- **Qué cuesta equivocarse.** Por cada 1.000 inmuebles se gastan 530 en errores no revisados y 300 en revisión: **830 en total** en
  validación cruzada (759 en la prueba).
- **Cuánto vale.** Frente a revisar todo (1.000) se ahorran **170 por cada 1.000** en validación (241 en la prueba, intervalo del 95%: 173
  a 310). No revisar nada cuesta 1.006.
- **Qué tan bien estima.** Kappa cuadrático 0,827 en validación y 0,834 en la prueba (0,807 a 0,861). Acierta el rango exacto en el 64% de
  los casos y a un rango o menos en el 96%. Los inmuebles que no se revisan aciertan 71,5% en la prueba.
- **Qué cambió frente a la iteración 1.** El modelo se elige por costo de negocio. Gana CatBoost ordinal, que además tiene el mejor kappa y
  AUC. El modelo anterior (LightGBM de regresión redondeada) casi iguala su kappa pero cuesta 83 más por cada 1.000.
- **Qué no está probado.** La regla de costo apenas supera a la regla de confianza de la iteración 1 (759 contra 775 en la prueba, con
  intervalos que se solapan). Y la prueba **no es limpia**: esas filas ya se vieron en la iteración 1.
- **Qué debe decidir negocio.** El costo real de una revisión frente al de un error, y la capacidad de revisión. La regla solo aporta en una
  franja: con revisión muy barata conviene revisar todo y con revisión cara conviene no revisar.
- **Recomendación principal:** capturar el precio exacto de venta, no solo el rango. Permitiría una regresión directa y umbrales a medida.

Sobre las cifras de validación: la de 825 aplica el tope del 30% dentro de cada fold y promedia los 5 (es la del torneo); la de 830 aplica
el mismo tope una sola vez sobre todo el 80% de desarrollo (es la de las políticas).

## 1. Datos y partición

9.990 inmuebles y 14 predictoras crudas. El 99% es de Austin y el 94% son casas unifamiliares. No hay fechas, así que la partición es
estratificada y no temporal: **80% de desarrollo** (el mismo de la iteración 1, con 5 folds), **10% de prueba** (se abre una vez) y
**10% de producción simulada** (solo para el DAG, el monitoreo y la inferencia). Los montos de precio del anuncio se enmascaran (5,8% de
las descripciones cambia) y los valores imposibles se rechazan con el nombre de la columna. `uid` no es predictor. Ver los notebooks 02 y 03.

## 2. Variables

De 14 predictoras crudas salen 50 variables. Cada grupo se midió con y sin él en los mismos folds (notebook 04). 

| Cambio | Δ kappa | ¿Supera la variación? | Decisión |
|---|---|---|---|
| Quitar las originales (`base`) | −0,0141 | Sí | Se quedan |
| Quitar las geográficas | −0,0061 | Sí | Se quedan |
| Quitar ratios / categorías / señales de texto | −0,0010 / −0,0024 / −0,0022 | No | Se quedan (sin evidencia para quitarlas) |
| Agregar el precio medio de los 10 vecinos (ajustado por fold, sin fuga) | +0,0038 | No | No se adopta |
| Quitar `home_age`, `log_lot`, `kw_priceamt` | +0,0001 | No | Se quitan: redundantes o rastro del precio |

La variación del kappa entre folds en este experimento es 0,0051.

## 3. Torneo y selección

Dieciocho variantes con los parámetros por defecto de cada librería y los mismos 5 folds (notebook 05). Regla (FR-106): el menor costo
entre las de kappa al menos igual al mejor menos 0,01.

![Costo del torneo](figures/tournament_cost.png)

| Variante | Costo por 1.000 | Kappa | Acierto | ECE calibrado |
|---|---|---|---|---|
| **CatBoost ordinal (elegido)** | **825 ± 32** | **0,827** | 0,638 | 0,020 |
| LightGBM multinomial | 841 ± 39 | 0,812 | 0,624 | 0,013 |
| LightGBM ordinal | 846 ± 31 | 0,822 | 0,626 | 0,030 |
| CatBoost multinomial | 853 ± 39 | 0,819 | 0,624 | 0,019 |
| XGBoost ordinal | 881 ± 48 | 0,814 | 0,620 | 0,055 |
| LightGBM regresión redondeada (iteración 1) | 908 ± 23 | 0,826 | 0,618 | 0,076 |
| Logística ordinal con texto | 939 ± 17 | 0,800 | 0,584 | 0,019 |
| Vecinos por ubicación (referencia) | 1.117 ± 35 | 0,712 | 0,532 | 0,063 |
| Clase más frecuente (referencia) | 3.073 ± 44 | 0,000 | 0,236 | 0,000 |

- Todos corren con los **parámetros por defecto de cada librería** (más la semilla).
- El ranking por costo se parece al del AUC (correlación de rangos 0,91) y menos al del kappa (0,72). CatBoost ordinal es primero en los tres.
- El ganador se distingue del tercero y del cuarto (intervalos de la diferencia [4; 38] y [11; 45]), no con claridad del segundo ([−2; 35]).
- **Optimización (notebook 06).** Hubo 20 ensayos de Optuna por finalista, con el costo como objetivo. En inmuebles reservados que la
  búsqueda no vio, ninguna mejora se sostuvo (CatBoost ordinal optimizado costó 28 más, con intervalo de −0 a 57). Se conservan los
  parámetros por defecto.

## 4. Calibración y prueba

Las probabilidades del modelo eran algo demasiado seguras. Una temperatura de 1,150, aprendida con predicciones fuera de fold, baja el ECE
de 0,023 a 0,020 (criterio < 0,05). Las decisiones se congelaron en `reports/artifacts/frozen_decisions.json` antes de abrir la prueba.

![Calibración](figures/calibration.png)

| Métrica | Validación cruzada | Prueba (10%, no limpia) |
|---|---|---|
| Kappa cuadrático | 0,827 | 0,834 (0,807 a 0,861) |
| Acierto | 0,638 | 0,644 (0,615 a 0,675) |
| Acierto ±1 rango | 0,953 | 0,965 |
| Error medio en rangos | 0,418 | 0,404 |
| ECE | 0,020 | 0,028 |
| Costo por 1.000 | 825 | 759 |
| Recall por rango | | 0,48 / 0,68 / 0,59 / 0,63 / 0,79 |

La prueba se volvió a abrir al corregir los parámetros del torneo; la cifra que se defiende es la de validación cruzada.

![Matriz de confusión](figures/confusion_matrix.png)

- El 64,4% de los inmuebles se acierta, el 32,1% falla por un rango y el 3,5% por dos o más. De esos errores grandes, el 71% queda en
  revisión.
- Otros tipos de inmueble (6% del total) aciertan 0,48 contra 0,65 de las casas unifamiliares.
- Lo que más pesa en el modelo (SHAP, con muestra de desarrollo) es la distancia al centro, el tamaño del lote y la interacción calificación
  escolar × baños. Son variables correlacionadas: la importancia describe al modelo, no causa el precio.

## 5. Impacto en el negocio y marco de actuación

![Costo por política](figures/policy_costs.png)
![Costo contra capacidad](figures/cost_vs_capacity.png)

| Política | Desarrollo (fuera de fold) | Prueba |
|---|---|---|
| Revisar todo | 1.000 | 1.000 |
| No revisar nada | 1.006 (964 a 1.045) | 923 (815 a 1.021) |
| Regla de la iteración 1 (menor confianza) | 855 (824 a 887) | 775 (699 a 849) |
| **Regla de costo esperado** | **830 (801 a 857)** | **759 (690 a 827)** |

### Cuánto cuesta equivocarse, cuánto revisar y cuánto se ahorra

| Por cada 1.000 inmuebles (validación) | Revisar | Equivocarse | Total | Ahorro frente a revisar todo |
|---|---|---|---|---|
| Revisar todo | 1.000 | 0 | 1.000 | 0 |
| No revisar nada | 0 | 1.006 | 1.006 | −6 |
| **Modelo + revisar el 30%** | **300** | **530** | **830** | **170** |

A modo de ilustración, si una revisión costara $20.000 COP (**cifra inventada**), el ahorro serían unos $3,4 millones por lote de 1.000
inmuebles, cerca de $177 millones al año.

- **Capacidad.** Con 10% el costo es 910; con 30%, 830; con 50%, 794. Pasar de 30% a 50% ahorraría 36 por cada 1.000: conviene preguntar a
  negocio si puede revisar más.
- **Sensibilidad.** De 75 combinaciones de costo de revisión (0,5 a 3), capacidad (10% a 100%) y escala del error (×0,5 a ×2), la regla gana
  claramente en 30, empata en 25 (diferencia de 2 o menos) y pierde en 20.
- **Muestra de auditoría.** El 5% de los no revisados, elegido al azar, se revisa igual. Mide el desempeño sin el sesgo de la revisión; suma
  unos 5 por cada 1.000 al costo.

| Situación | Acción |
|---|---|
| Lote normal | 70% con la estimación, 30% a revisión por costo esperado y 5% de los no revisados a auditoría |
| PSI o CSI en alerta al puntuar | El lote va entero a revisión; revisar la ingesta antes de reentrenar |
| Alerta repetida o desempeño bajo cuando llegan los precios | DAG de reentrenamiento; se promueve solo con aprobación manual |
| La auditoría acierta 10 puntos menos que los no revisados | Reajustar la regla de revisión |

Detalle: `reports/decision_framework.md` y `reports/monitoring_plan.md`.

## 6. Operación

Todo el flujo corre en local con la misma estructura que tendría en AWS (`docs/architecture/system_batch.pdf`):

- Ingesta a `lake/raw/ingest_date=`.
- dbt staging con pruebas de calidad (DuckDB; en AWS, Athena).
- Predicción con el mismo paquete, guardada en Parquet en `lake/predictions/scoring_date=/model_version=`.
- dbt marts que cruzan cada precio con la última predicción anterior a la venta.
- Monitoreo.

El DAG `score_weekly` corrió cuatro semanas con `airflow dags test`, todas con éxito. El DAG `retrain` espera una aprobación manual antes
de promover. Todos los ensayos quedaron en MLflow local y el modelo vigente tiene el alias `champion`.

**Simulación de monitoreo** (`reports/monitoring_simulation.md`, rotulada como simulada). En la semana 3 se inyectó una falla: el lote
llega en m² en lugar de pies². Solo esa semana alertó al puntuar (PSI 0,406; CSI del lote 6,68). Cuando llegaron los precios, esa semana
acertó 40,3% contra 61% a 70% de las demás.

![Simulación](figures/monitoring_simulation.png)

**Nada está desplegado en AWS.**

## 7. Literatura

Ver `docs/literature.md` (solo referencias con el abstract leído):

- Frank y Hall (2001): base del enfoque ordinal; en esta iteración, la variante ordinal gana en los tres boosting.
- Grinsztajn et al. (2022): árboles en datos tabulares medianos.
- Hendrickx et al. (2021): rechazo por baja confianza.
- Guo et al. (2017): calibración por temperatura, propuesta para redes neuronales y aplicada aquí a boosting.
- Białek et al. (2024): estimar desempeño sin etiquetas, como línea futura.
- Geerts et al. (2024): sigue por verificar.

## 8. Limitaciones

- La prueba no es limpia, y la ventaja de la regla de costo sobre la de confianza es pequeña y no está demostrada.
- Sin fechas no hay validación temporal, y la deriva de la simulación es inyectada, no observada.
- Casi todo es Austin y casas unifamiliares: el modelo no generaliza a otros mercados.
- Costos, capacidad y el supuesto de que la revisión acierta no están validados con negocio.
- La calibración es buena en promedio, no por segmento.
- El modelo se entrenó con el 80% de los datos.

## 9. Próximos pasos

1. Validar costos y capacidad con negocio; probar la matriz asimétrica (subestimar puede costar más que sobrestimar).
2. Capturar el precio exacto de venta.
3. Confirmar la regla con los primeros lotes con precio real y con la muestra de auditoría.
4. Reentrenar con el 100% de los datos y con una fecha de corte.
5. Desplegar con aprobación: S3, MWAA y dbt-athena.
