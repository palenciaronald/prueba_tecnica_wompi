# Marco de decisión: qué inmuebles revisar

Versión de la iteración 2. Reemplaza la regla de la iteración 1 (menor confianza), que queda como referencia de comparación.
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
   del rango por el costo de equivocarse en ese rango. Las probabilidades están calibradas (temperatura 1,236).
2. Se **revisa** el inmueble si ese costo esperado supera el de revisar (1).
3. Con tope: a lo sumo el 30% del lote, empezando por el costo esperado más alto.
4. Una muestra aleatoria de los no revisados también se revisa (muestra de auditoría, ver el plan de monitoreo).

La regla no mira solo la confianza: un inmueble con confianza media en el extremo del rango pesa más que uno con la misma confianza en el centro,
porque equivocarse allí tiene más probabilidad de ser un error de dos o más rangos.

## Qué tanto vale

Costo por 1.000 inmuebles (menor es mejor), con intervalo del 95% por remuestreo:

| Política | Desarrollo, fuera de fold | Prueba (10%, no limpia) |
|---|---|---|
| Revisar todo | 1.000 | 1.000 |
| No revisar nada | 1.023 (982 a 1.062) | 945 (839 a 1.053) |
| Regla de la iteración 1 (menor confianza) | 865 (832 a 895) | 804 (718 a 883) |
| **Regla de costo esperado** | **817 (789 a 844)** | **801 (726 a 873)** |

- La regla cuesta menos que revisar todo y que no revisar nada, en desarrollo y en la prueba (SC-101 cumplido).
- Frente a la regla de la iteración 1 gana en desarrollo (48 por 1.000) pero **no se distingue en la prueba** (3 por 1.000, con intervalos que se solapan casi por completo).
- Los inmuebles no revisados se aciertan en 70,2% (desarrollo) y 71,5% (prueba), contra 63,4% y 64,5% de acierto global: el grupo que se gestiona con la
  estimación es más fiable que el promedio.

![Costo por política](figures/policy_costs.png)

## Capacidad de revisión

![Costo contra capacidad](figures/cost_vs_capacity.png)

| % del lote revisado | Costo por 1.000 | Acierto de los no revisados |
|---|---|---|
| 0 | 1.023 | 0,634 |
| 10 | 919 | 0,659 |
| 20 | 852 | 0,683 |
| 30 | 817 | 0,702 |
| 50 | 811 | 0,746 |

El 30% está en el codo de la curva: revisar menos cuesta mucho más y revisar más casi no ahorra. Solo el 58,8% de los inmuebles supera el umbral
de costo, así que más capacidad no cambia la regla.

## Sensibilidad a los supuestos

Se movieron el costo de revisar (0,5 a 3), la capacidad (10% a 100%) y la escala del error (×0,5 a ×2). La regla gana en 56 de 75 combinaciones.

| Cuándo deja de convenir | Por qué |
|---|---|
| Revisar cuesta 0,5 o menos | Revisar todo (500 por 1.000) es más barato que cualquier modelo, salvo con capacidad total |
| Revisar cuesta 2 o más | No hay casi nada que revisar: la regla empata con no revisar |
| Los errores cuestan el doble y la capacidad es de 50% o menos | No alcanza la capacidad para evitar los errores grandes |

**Qué debe validar negocio antes de confiar en las cifras absolutas:** el costo real de una revisión frente al de un error de uno y de dos o más rangos,
y la capacidad de revisión disponible.

## Errores y carga (prueba)

- 64,5% se acierta, 31,6% falla por un rango, 3,0% por dos y 0,9% por tres o más.
- De los 39 errores de dos o más rangos, 22 (56%) quedan en revisión.
- La revisión se concentra en los rangos intermedios: 46% de los estimados `350000-450000` y 38% de los `450000-650000`, contra 19% a 21% en los otros tres.
- Otros tipos de inmueble (distintos de casa unifamiliar, 6%) tienen peor acierto (0,48 contra 0,65): conviene revisarlos por política.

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
