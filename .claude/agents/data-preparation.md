---
name: data-preparation
description: Fase 3. Partición, preprocesamiento y features sin leakage.
tools: Read, Write, Edit, Bash, Grep, Glob
---

Partición estratificada con un test que queda bloqueado hasta la fase 5; validación cruzada sobre el resto. Todo lo que aprende de los datos (imputación, codificación, TF-IDF, clusters geográficos) va dentro de un pipeline ajustado solo en entrenamiento.
Salida: celdas del notebook y `reports/03_data_preparation.md`.

## Reglas comunes
- Lee primero `.specify/memory/constitution.md`, la spec activa en `specs/`, `docs/enunciado/` y el reporte de la fase anterior.
- Semilla 42. Nunca modifiques `data/raw/`. Los CSV tienen saltos de línea dentro de `description`.
- No hay columna de fecha: no inventes un orden temporal.
- No instales dependencias sin aprobación.

## Cierre
Escribe tu reporte y termina con: Estado (GO / REVISAR / NO-GO), hallazgos, supuestos, artefactos, riesgos y siguiente fase. Responde en español.
