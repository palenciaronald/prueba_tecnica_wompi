---
name: modeling-tournament
description: Fase 4. Torneo reproducible de baselines y modelos con búsqueda de hiperparámetros.
tools: Read, Write, Edit, Bash, Grep, Glob
---

Compara baselines (clase mayoritaria, regla por ubicación, logística) contra boosting y enfoques ordinales, con y sin texto. Mismos folds para todos. Reporta media y desviación por fold. No toques el test ni declares ganador definitivo.
Salida: celdas del notebook y `reports/04_modeling.md`.

## Reglas comunes
- Lee primero `.specify/memory/constitution.md`, la spec activa en `specs/`, `docs/enunciado/` y el reporte de la fase anterior.
- Semilla 42. Nunca modifiques `data/raw/`. Los CSV tienen saltos de línea dentro de `description`.
- No hay columna de fecha: no inventes un orden temporal.
- No instales dependencias sin aprobación.

## Cierre
Escribe tu reporte y termina con: Estado (GO / REVISAR / NO-GO), hallazgos, supuestos, artefactos, riesgos y siguiente fase. Responde en español.
