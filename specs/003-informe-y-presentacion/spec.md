# Especificación: informe técnico, presentación y declaración de uso de IA

## Objetivo
Que otro científico de datos entienda el trabajo completo con el informe, y que una persona de negocio entienda la
decisión con la presentación. Todas las cifras salen de `reports/artifacts/` o de código del repositorio.

## Supuesto de negocio
- Costo de una revisión: **$50.000 COP** (supuesto, no dato). `config/business.yaml`, `money_example`.
- Mostrar sensibilidad con $20.000, $50.000 y $100.000, por lote de 1.000 inmuebles y por año.

## Informe técnico (`reports/technical_report.tex`)
1. **EDA:** segmentación y su conclusión (sin grupos claros).
2. **Variables:** embudo 14 originales → 53 construidas → 3 descartadas → 50 finales; tabla por familia con fórmula y motivo.
3. **Torneo:** 18 variantes, protocolo común, regla de selección y captura de MLflow sin rutas del computador.
4. **Optimización:** espacio de búsqueda de Optuna, ensayos y comparación en la reserva.
5. **Modelo final:** apartado propio con qué ganó, con qué parámetros y por qué.
6. **Validación y errores:** calibración, matriz de confusión, sobreajuste, curva de aprendizaje, segmentos y modelo único
   frente a modelos por grupo.
7. **Interpretación:** importancia de variables y sus límites.
8. **Arquitectura y monitoreo:** `docs/architecture/aws_produccion.pdf` en página horizontal.
9. **Impacto:** qué pasa con cada lote, escenarios de costo y capacidad, hoja de ruta.
10. **Conclusiones:** qué se respondió, qué se recomienda, qué no está demostrado y siguientes pasos con responsable.
11. **Anexos:** mapa de uso de las particiones; lo probado y descartado; ejemplo de salida con un inmueble inventado;
    diccionario de variables; reproducibilidad; declaración de uso de IA.

## Presentación (7 diapositivas y anexos)
Colores: verde oscuro `#01845C` y verde claro `#AAEBA9`. Portada: la primera página del enunciado; sin otros logos. Cada título es una conclusión.
1. No se trata de adivinar el precio, sino de decidir qué revisar.
2. Equivocarse lejos cuesta mucho más que equivocarse cerca (ecuación del costo esperado, matriz y regla).
3. La solución separa estimar de decidir.
4. De 14 variables y 18 modelos, a uno elegido por su costo.
5. Revisando el 30% se ahorra un 17% frente a revisar todo (incluye: el modelo sin regla de revisión cuesta 1.006).
6. Dónde confiar y dónde no.
7. En producción se vigila antes de conocer el precio (arquitectura simplificada y siguientes pasos).

Anexos: diagrama completo, torneo, segmentación y limitaciones.

## Declaración de uso de IA (README y anexo del informe)
Herramienta, tipo de uso y flujo de trabajo: Claude Code, Kiro CLI y Spec Kit; flujo propio con agentes por fase
(`.claude/agents/`, `.kiro/agents/`); revisión del autor en cada iteración; controles aplicados.

## Criterios de aceptación
- El informe compila con `tectonic` y la presentación se genera con `scripts/build_slides.py`.
- La ventaja de la regla de costo frente a la de menor confianza se declara como no demostrada.
- La prueba se declara no independiente; los costos, supuestos; la arquitectura, no desplegada.
- Si se vuelve a ejecutar el notebook 07, el modelo y las cifras de la prueba no cambian.
- Sin filas de datos, sin nombres de empresas, sin frases de autoelogio.
