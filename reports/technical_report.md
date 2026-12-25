# Informe técnico: estimación del rango de precio de inmuebles

## Resumen ejecutivo
Se construyó un modelo que asigna a cada inmueble uno de 5 rangos de precio ordenados (`0-250000` a `650000+`) y marca cuáles deben
pasar a revisión detallada. El modelo elegido es una regresión LightGBM sobre el rango, redondeada, sin texto.
En el 20% de test (usado una sola vez) logra kappa cuadrático 0,850, acierto 64,1% y 96,8% de las predicciones a un rango o menos del
real; el error medio es 0,395 rangos. Los resultados superan con holgura al azar (acierto 23,6% con la clase mayoritaria) y a una regla
por ubicación (QWK 0,718 en validación cruzada).

Dos límites importan para negocio. Primero, el modelo se equivoca por un rango en 1 de cada 3 inmuebles, con tendencia a acercar los
extremos al centro. Segundo, la regla inicial de revisión por confianza **no cumplió** el criterio de calidad (los no revisados acertaron
63,3% frente a 64,1% global); se rediseñó con evidencia fuera de fold y debe confirmarse con precios reales.
**Recomendación principal: capturar el precio exacto de venta, no solo el rango.** Permitiría regresión directa, umbrales a medida y
una señal de incertidumbre mejor.

## 1. Datos
9.990 registros, 15 variables, sin nulos salvo una descripción. El 99% son de Austin y el 94% casas unifamiliares. No hay fecha, así que la
partición es estratificada (80/20, semilla 42) y no se puede medir degradación en el tiempo. Los montos de precio escritos en la
descripción se enmascaran (4,3% de los anuncios traía `$` con un número) y `uid` no se usa como predictor.
Detalle: `reports/02_data_understanding.md`.

## 2. Método
Torneo de 14 modelos con y sin texto, mismos 5 folds, selección por kappa cuadrático con desempate por simplicidad
(`reports/04_modeling.md`). Se incluyeron baselines, modelos lineales, árboles, boosting y variantes ordinales
(Frank y Hall y regresión redondeada). Optuna sobre los 3 mejores modelos (16 a 20 intentos cada uno).

| Variante | QWK (CV) | Acierto | ±1 rango |
|---|---|---|---|
| Clase mayoritaria | 0,000 | 0,236 | 0,591 |
| Vecinos por ubicación | 0,718 | 0,533 | 0,900 |
| Logística ordinal con texto | 0,799 | 0,586 | 0,946 |
| XGBoost ordinal | 0,826 | 0,636 | 0,953 |
| **LightGBM regresión redondeada (elegido)** | **0,827** | 0,621 | 0,958 |

Los tres mejores árboles difieren en menos de una desviación estándar entre folds; se eligió el más simple.
El texto ayudó a los modelos lineales (+0,008 a +0,013) y no a los árboles. El afinado de hiperparámetros subió el QWK a lo sumo 0,004.

## 3. Resultados
| Métrica | CV (5 folds) | Test |
|---|---|---|
| Kappa cuadrático | 0,8270 | 0,8495 |
| Acierto | 0,6209 | 0,6406 |
| Acierto ±1 rango | 0,9581 | 0,9680 |
| Error medio en rangos | 0,4274 | 0,3949 |
| Recall por rango | 0,508 / 0,635 / 0,616 / 0,589 / 0,726 | 0,578 / 0,645 / 0,639 / 0,596 / 0,736 |

El test salió mejor que la validación cruzada (+0,0225 de QWK); se interpreta como variación de muestra y no como mejora real.
Errores en test: 64,1% exactos, 32,7% por un rango y 3,3% por dos o más. `0-250000` se sobrestima en 42,2% de sus casos y
`650000+` se subestima en 26,4%. Single Family: QWK 0,853; otros tipos (105 casos): 0,769. Las ciudades fuera de Austin suman 26 casos y
no permiten conclusiones. Variables más influyentes (SHAP): `school_x_bath` (producto de calificación escolar y baños) y distancia al centro.

## 4. Calibración y revisión detallada
Las probabilidades están subestimadas (ECE 0,107 en test): sirven para ordenar, no como probabilidad literal.
La regla inicial (revisar todos los predichos `650000+` y completar con la menor confianza hasta 30%) mandó a revisión a la clase
mejor predicha y dejó a los no revisados por debajo del promedio, tanto fuera de fold (0,605 vs 0,621) como en test (0,633 vs 0,641).
Con predicciones fuera de fold se compararon alternativas: revisar solo por menor confianza deja a los no revisados en 0,677
(±1 rango 0,965) con 30% de capacidad. Es la regla vigente. **No se evaluó en test** porque este se usó una sola vez; se confirma con los
primeros lotes con precio real. Marco de actuación: `reports/decision_framework.md`.

## 5. Sistema en producción
Diseño batch en AWS (`docs/architecture/`): ingesta semanal a S3, orquestación con Step Functions, inferencia con el mismo paquete,
predicciones en Parquet particionadas por `scoring_date` y `model_version`, consulta con Glue y Athena, y monitoreo semanal.
Para saber si el modelo sigue sirviendo: PSI de predicciones y CSI de variables en cada lote (señal temprana) y, cuando llegan los precios,
acierto y kappa por lote cruzando por `uid` y fecha de scoring. Reglas de actuación en `reports/monitoring_plan.md`.
**Nada de esto está desplegado**: solo existen el código, los workflows y una plantilla de infraestructura, que requiere aprobación.

## 6. Literatura
Ver `docs/literature.md`. Respaldan el enfoque ordinal (Frank y Hall) y el uso de árboles en datos tabulares medianos (Grinsztajn et al.).
El rechazo por baja confianza se apoya en la revisión de Hendrickx et al. Un artículo sobre redes de grafos y precios de vivienda
(Geerts et al.) quedó por verificar porque no se pudo abrir.

## 7. Limitaciones
- Sin fecha: no hay validación temporal ni medida de degradación.
- Casi todo Austin y casas unifamiliares: no generaliza a otros mercados.
- Costos del error y capacidad de revisión supuestos, sin validar con negocio.
- Afinado con los mismos folds de la validación: ligeramente optimista.
- Calibración débil y señal de incertidumbre moderada (AUC 0,65 fuera de fold).
- El modelo se entrenó con el 80% de los datos; el 20% de test no se reincorporó.

## 8. Próximos pasos
1. Validar costos y capacidad con negocio; considerar costo asimétrico.
2. Capturar el precio exacto de venta.
3. Confirmar la regla de revisión con los primeros lotes con precio real.
4. Reentrenar con el 100% de los datos y con una fecha de corte para validar en el tiempo.
5. Mejorar calibración (isotónica) y probar una señal de incertidumbre propia.
6. Aprobar y desplegar la plantilla de infraestructura y el monitoreo semanal.
