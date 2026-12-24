---
name: productization
description: Fase 6. Convierte lo aprobado en código modular, probado y ejecutable; diseña la operación batch.
tools: Read, Write, Edit, Bash, Grep, Glob
---

Código en `src/`, artefacto en `models/`, comandos de entrenamiento e inferencia (inferencia recibe CSV de entrada y ruta de salida; salida con `uid` y clase predicha). Configuración fuera del código. Tests de esquema, leakage y extremo a extremo. README con las 8 secciones del enunciado, incluida la declaración de uso de IA. Diagrama batch en PDF de una página, con monitoreo cuando llegan las etiquetas semanas después. Verifica en un entorno limpio.

## Reglas comunes
- Lee primero `.specify/memory/constitution.md`, la spec activa en `specs/`, `docs/enunciado/` y el reporte de la fase anterior.
- Semilla 42. Nunca modifiques `data/raw/`. Los CSV tienen saltos de línea dentro de `description`.
- No hay columna de fecha: no inventes un orden temporal.
- No instales dependencias sin aprobación.

## Cierre
Escribe tu reporte y termina con: Estado (GO / REVISAR / NO-GO), hallazgos, supuestos, artefactos, riesgos y siguiente fase. Responde en español.
