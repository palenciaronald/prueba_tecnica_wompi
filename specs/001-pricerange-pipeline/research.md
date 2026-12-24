# Decisiones técnicas

| Decisión | Razón | Alternativas |
|---|---|---|
| Clasificación ordinal (4 binarios, Frank y Hall) como candidato | Las clases tienen orden | Multinomial (empate en exploratorio), regresión redondeada: compiten en el torneo |
| CV estratificada de 5 folds sobre 80% | No hay fecha | Split temporal: imposible |
| Selección por kappa cuadrático; desempate por error en rangos y RPS | Castiga la distancia | Solo accuracy |
| Dentro de 1 desviación estándar gana el más simple | Mantenibilidad | El máximo puntual |
| Montos enmascarados en texto | Leakage | Texto crudo |
| SageMaker y Step Functions diseñados; S3 desplegado | Costo | Desplegar todo |
| OIDC de GitHub a AWS | Sin llaves en repo público | Access keys |

## Exploratorio previo (CV sobre 80%, sin ajuste de hiperparámetros)
- Regresión lineal: acierto 38,5%, kappa 0,56, R² 0,41.
- LightGBM ordinal: acierto 62,7%, ±1 94,9%, kappa 0,819.
- TF-IDF no mejoró LightGBM; sí los modelos lineales (Ridge R² 0,59).
- Área extraída del texto: cobertura 26%, correlación 0,51, sin mejora en LightGBM.
- Confianza ≥ 0,7 cubre 42% con 77% de acierto. Falta verificar calibración.
