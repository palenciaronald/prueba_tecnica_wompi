# Informe técnico: estimación del rango de precio y decisión de revisión

Iteración 2. Cada cifra sale de un notebook ejecutado (`notebooks/00_resumen.ipynb` las reúne) o de `reports/artifacts/`.
Los costos son **supuestos** en unidades relativas (1 = una revisión detallada) y deben validarse con negocio.

## Resumen ejecutivo

Cada semana llega un lote de inmuebles. Para cada uno, el modelo estima su rango de precio (5 rangos ordenados) y una regla decide si
basta con la estimación o conviene una revisión detallada. La regla revisa un inmueble cuando el costo esperado de aceptar la estimación
supera el de revisarlo, hasta el 30% del lote.

- **Qué cuesta.** Con los costos supuestos, la política cuesta **817 por 1.000 inmuebles** en validación cruzada y **801** en la prueba.
  Revisar todo cuesta 1.000 y no revisar nada, 1.023 (validación) y 945 (prueba). El ahorro frente a revisar todo es de 199 por 1.000 en
  la prueba (intervalo del 95%: 127 a 274).
- **Qué tan bien estima.** Kappa cuadrático 0,824 en validación y 0,836 en la prueba (0,810 a 0,861). Acierta el rango exacto en el
  64% de los casos y a un rango o menos en el 96%. Los inmuebles que no se revisan aciertan 71,5% en la prueba.
- **Qué cambió frente a la iteración 1.** El modelo se elige por costo, no por kappa. El ganador es XGBoost ordinal con probabilidades
  calibradas. El modelo anterior (LightGBM de regresión redondeada) tenía el mejor kappa pero quedaba décimo por costo.
- **Qué no está probado.** En la prueba, la regla de costo (801) no se distingue de la regla de confianza de la iteración 1 (804). Y la
  prueba **no es limpia**: esas filas ya se vieron en la iteración 1. No se usó para elegir nada.
- **Qué debe decidir negocio.** El costo real de una revisión frente al de un error, y la capacidad de revisión. Si revisar cuesta la
  mitad de lo supuesto, revisar todo pasa a ser lo más barato. Si los errores cuestan el doble, hace falta revisar más de la mitad del lote.
- **Recomendación principal:** capturar el precio exacto de venta, no solo el rango. Permitiría una regresión directa y umbrales a medida.

Sobre las cifras de validación: la cifra de 822 aplica el tope del 30% dentro de cada fold y promedia los 5 (es la del torneo); la de 817 aplica el mismo tope una sola vez sobre todo el 80% de desarrollo (es la de las políticas).

## 1. Datos y partición

9.990 inmuebles y 14 predictoras crudas. El 99% es de Austin y el 94% son casas unifamiliares. No hay fechas, así que la partición es
estratificada y no temporal: **80% de desarrollo** (el mismo de la iteración 1, con 5 folds), **10% de prueba** (se abre una vez) y
**10% de producción simulada** (solo para el DAG, el monitoreo y la inferencia). Los montos de precio del anuncio se enmascaran (5,8% de
las descripciones cambia) y los valores imposibles se rechazan con el nombre de la columna. `uid` no es predictor. Ver los notebooks 02 y 03.

## 2. Variables

De 14 predictoras crudas salen 50 variables. Cada grupo se midió con y sin él en los mismos folds (notebook 04). La variación del kappa
entre folds es 0,0039.

| Cambio | Δ kappa | ¿Supera la variación? | Decisión |
|---|---|---|---|
| Quitar las originales (`base`) | −0,0092 | Sí | Se quedan |
| Quitar las geográficas | −0,0081 | Sí | Se quedan |
| Quitar ratios / categorías / señales de texto | −0,0004 / −0,0029 / +0,0022 | No | Se quedan (sin evidencia para quitarlas) |
| Agregar el precio medio de los 10 vecinos (ajustado por fold, sin fuga) | +0,0039 | No | No se adopta |
| Quitar `home_age`, `log_lot`, `kw_priceamt` | +0,0014 | No | Se quitan: redundantes o rastro del precio |

## 3. Torneo y selección

Dieciocho variantes con los parámetros por defecto de cada librería y los mismos 5 folds (notebook 05). Regla (FR-106): el menor costo
entre las de kappa al menos igual al mejor menos 0,01.

![Costo del torneo](figures/tournament_cost.png)

| Variante | Costo por 1.000 | Kappa | Acierto | ECE calibrado |
|---|---|---|---|---|
| **XGBoost ordinal (elegido)** | **822 ± 17** | 0,824 | 0,634 | 0,016 |
| CatBoost ordinal | 826 ± 21 | 0,824 | 0,633 | 0,024 |
| XGBoost multinomial | 835 ± 26 | 0,819 | 0,628 | 0,014 |
| LightGBM ordinal | 840 ± 22 | 0,821 | 0,630 | 0,026 |
| LightGBM regresión redondeada (iteración 1) | 897 ± 30 | **0,829** | 0,621 | 0,074 |
| Logística ordinal con texto | 939 ± 17 | 0,800 | 0,584 | 0,019 |
| Vecinos por ubicación (referencia) | 1.171 ± 56 | 0,718 | 0,533 | 0,180 |
| Clase más frecuente (referencia) | 3.073 ± 44 | 0,000 | 0,236 | 0,000 |

- El ranking por costo se parece al del AUC (correlación de rangos 0,95) y poco al del kappa (0,68). El costo premia probabilidades que
  ordenen bien, y eso explica la caída del modelo de la iteración 1: sus probabilidades eran una normal alrededor del valor predicho.
- Entre los cuatro primeros no hay diferencias reales: todos los intervalos de la diferencia de costo incluyen el cero.
- **Optimización (notebook 06).** Hubo 20 ensayos de Optuna por finalista, con el costo como objetivo. En inmuebles reservados que la
  búsqueda no vio, ninguna mejora se distinguió del ruido (por ejemplo, XGBoost optimizado costó 20 más, con intervalo de −13 a 58). Se
  conservan los parámetros por defecto.

## 4. Calibración y prueba

Las probabilidades del modelo eran algo demasiado seguras. Una temperatura de 1,236, aprendida con predicciones fuera de fold, baja el ECE
de 0,041 a 0,016 (criterio < 0,05). Las decisiones se congelaron en `reports/artifacts/frozen_decisions.json` antes de abrir la prueba.

![Calibración](figures/calibration.png)

| Métrica | Validación cruzada | Prueba (10%, no limpia) |
|---|---|---|
| Kappa cuadrático | 0,824 | 0,836 (0,810 a 0,861) |
| Acierto | 0,634 | 0,645 (0,617 a 0,676) |
| Acierto ±1 rango | 0,951 | 0,961 |
| Error medio en rangos | 0,424 | 0,405 |
| ECE | 0,014 | 0,028 |
| Costo por 1.000 | 822 | 801 |
| Recall por rango | | 0,50 / 0,67 / 0,58 / 0,64 / 0,81 |

![Matriz de confusión](figures/confusion_matrix.png)

- El 64,5% de los inmuebles se acierta, el 31,6% falla por un rango y el 3,9% por dos o más. De esos errores grandes, el 56% queda en
  revisión.
- Otros tipos de inmueble (6% del total) aciertan 0,48 contra 0,65 de las casas unifamiliares.
- Lo que más pesa en el modelo (SHAP, con muestra de desarrollo) es la distancia al centro, la interacción calificación escolar × baños y
  el tamaño del lote. Son variables correlacionadas: la importancia describe al modelo, no causa el precio.

## 5. Impacto en el negocio y marco de actuación

![Costo por política](figures/policy_costs.png)
![Costo contra capacidad](figures/cost_vs_capacity.png)

| Política | Desarrollo (fuera de fold) | Prueba |
|---|---|---|
| Revisar todo | 1.000 | 1.000 |
| No revisar nada | 1.023 (982 a 1.062) | 945 (839 a 1.053) |
| Regla de la iteración 1 (menor confianza) | 865 (832 a 895) | 804 (718 a 883) |
| **Regla de costo esperado** | **817 (789 a 844)** | **801 (726 a 873)** |

- La capacidad del 30% está en el codo de la curva. Con 10% el costo sube a 919; con 50% apenas baja a 811.
- **Sensibilidad.** La regla gana en 56 de 75 combinaciones de costo de revisión (0,5 a 3), capacidad (10% a 100%) y escala del error
  (×0,5 a ×2).
- **Muestra de auditoría.** El 5% de los no revisados, elegido al azar, se revisa igual. Mide el desempeño sin el sesgo de la revisión y su
  costo entra en la métrica.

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
llega en m² en lugar de pies². Solo esa semana alertó al puntuar (PSI 0,468; CSI del lote 6,68). Cuando llegaron los precios, esa semana
acertó 43,2% contra 63% a 67% de las demás.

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

- La prueba no es limpia, y la ventaja de la regla de costo sobre la de confianza no se confirma en ella.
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
