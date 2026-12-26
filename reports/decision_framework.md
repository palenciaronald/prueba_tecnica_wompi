# Marco de decisión: qué inmuebles revisar

La regla de menor confianza se usa como referencia de comparación.
Cifras de `notebooks/07_validacion_interpretacion.ipynb` y `reports/artifacts/test_results.json`.

## La decisión

Cada semana llega un lote. Para cada inmueble hay dos opciones: **gestionarlo con la estimación** o **revisarlo en detalle**.
Revisar tiene un costo fijo; aceptar una estimación equivocada cuesta según la distancia en rangos. **Todos los costos son supuestos**
en unidades relativas (`config/business.yaml`) y deben validarse con negocio:

| Concepto | Valor supuesto |
|---|---|
| Revisar un inmueble | 1 |
| Aceptar una estimación equivocada por 1 rango | 2 |
| Aceptar una estimación equivocada por 2 o más rangos | 8 |
| Acertar | 0 |
| Capacidad de revisión | 30% del lote |
| Resultado de una revisión | Se asume que deja el rango correcto |

## La regla vigente (`decision/cost.py`)

1. Para cada inmueble se calcula el **costo esperado de aceptar la estimación**: suma, sobre los rangos posibles, de la probabilidad
   del rango por el costo de equivocarse en ese rango. Las probabilidades están calibradas (temperatura 1,150).
2. Se **revisa** el inmueble si ese costo esperado supera el de revisar (1).
3. Con tope: a lo sumo el 30% del lote, empezando por el costo esperado más alto.
4. Una muestra aleatoria de los no revisados también se revisa (muestra de auditoría, ver el plan de monitoreo).

La regla no mira solo la confianza: un inmueble con confianza media en el extremo del rango pesa más que uno con la misma confianza en el centro,
porque equivocarse allí tiene más probabilidad de ser un error de dos o más rangos.

## Qué tanto vale

Costo por 1.000 inmuebles (menor es mejor), con intervalo del 95% por remuestreo:

| Política | Desarrollo, fuera de fold | Prueba (10%, no limpia) |
|---|---|---|
| Revisar todo (supera la capacidad) | 1.000 | 1.000 |
| Revisar el 30% al azar | 1.004 (975 a 1.032) | 946 (870 a 1.015) |
| No revisar nada | 1.006 (964 a 1.045) | 923 (815 a 1.021) |
| Regla de menor confianza | 855 (824 a 887) | 775 (699 a 849) |
| **Regla de costo esperado** | **830 (801 a 857)** | **759 (690 a 827)** |

- La regla cuesta menos que revisar todo, que no revisar nada y que revisar al azar la misma cantidad (criterio de éxito cumplido).
- Frente a la regla de menor confianza gana por poco (25 por 1.000 en desarrollo y 16 en la prueba), con intervalos que se solapan.
- Los inmuebles no revisados se aciertan en 70,1% (desarrollo) y 71,5% (prueba), contra 63,8% y 64,4% de acierto global.

![Costo por política](figures/policy_costs.png)

## Cuánto cuesta equivocarse, cuánto revisar y cuánto se ahorra

| Por cada 1.000 inmuebles (validación) | Revisar | Equivocarse | Total | Ahorro frente a revisar al azar |
|---|---|---|---|---|
| Revisar el 30% al azar | 300 | 704 | 1.004 | 0 |
| No revisar nada | 0 | 1.006 | 1.006 | −2 |
| **Modelo + revisar el 30%** | **300** | **530** | **830** | **174** |

A modo de ilustración, si una revisión costara $50.000 COP (**supuesto de negocio**), el ahorro serían unos $8,7 millones por lote de 1.000
inmuebles, cerca de $454 millones al año. Es costo de errores evitado, con la misma carga de revisión. Revisar todo (1.000) no es
una alternativa: supera el tope del 30%.

## Capacidad de revisión

![Costo contra capacidad](figures/cost_vs_capacity.png)

| % del lote revisado | Costo por 1.000 | Acierto de los no revisados |
|---|---|---|
| 0 | 1.006 | 0,638 |
| 10 | 910 | 0,663 |
| 20 | 854 | 0,682 |
| 30 | 830 | 0,701 |
| 50 | 794 | 0,753 |

Cada tramo adicional ahorra menos que el anterior, pero sobre el 30% todavía hay ganancia (36 por 1.000 hasta el 50%). Solo el 57% de los
inmuebles supera el umbral de costo: más capacidad que esa no cambia la regla.

## Sensibilidad a los supuestos

Se movieron el costo de revisar (0,5 a 3), la capacidad (10% a 100%) y la escala del error (×0,5 a ×2). De 75 combinaciones, la regla gana
claramente en 30, empata en 25 y pierde en 20.

| Cuándo no aporta | Por qué |
|---|---|
| Revisar cuesta 0,5 | Revisar todo (500 por 1.000) suele ser más barato |
| Revisar cuesta 2 o más | La regla casi no revisa: empata con no revisar |
| Los errores cuestan el doble y falta capacidad | No alcanza para evitar los errores grandes |

**Qué debe validar negocio antes de confiar en las cifras absolutas:** el costo real de una revisión frente al de un error de uno y de dos o
más rangos, y la capacidad de revisión disponible.

## Errores y carga (prueba)

- 64,4% se acierta, 32,1% falla por un rango, 2,6% por dos y 0,9% por tres o más.
- De los 35 errores de dos o más rangos, 25 (71%) quedan en revisión.
- La revisión se concentra en los rangos intermedios: 49% de los estimados `350000-450000` y 40% de los `450000-650000`, contra 14% a 19% en los otros tres.
- Otros tipos de inmueble (distintos de casa unifamiliar, 6%) tienen peor acierto (0,57 contra 0,64): conviene revisarlos por política.

![Matriz de confusión](figures/confusion_matrix.png)

## Qué hacer el lunes con el lote

| Grupo | Qué hacer |
|---|---|
| No revisado (70%) | Gestionar con el rango estimado; guardar la predicción para cruzarla con el precio real |
| Revisado por costo esperado (30%) | Revisión detallada por el analista; empezar por el costo esperado más alto |
| Muestra de auditoría (5% de los no revisados) | Revisar aunque la regla no lo pida, para medir el desempeño sin sesgo |
| Alerta de monitoreo | Seguir `reports/monitoring_plan.md` |

## Límites

- La confianza y el costo esperado ordenan el acierto de forma moderada; no hay una señal fuerte de incertidumbre.
- La ventaja de la regla de costo sobre la de confianza no está confirmada en la prueba.
- Los costos y la capacidad son supuestos; la matriz puede ser asimétrica (por ejemplo, subestimar más caro que sobrestimar) sin tocar el código.
- No hay precios reales con rezago: la regla no se ha medido en producción.
