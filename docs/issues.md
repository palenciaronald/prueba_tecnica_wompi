# Plantilla de issues (no publicados en GitHub)

Cada bloque se puede copiar como un issue. Etiquetas sugeridas: `fase-N`, `P1`/`P2`/`P3`.

## Hechos en la iteración 1 (para cerrar al publicar)
- [ ] **Setup del paquete y configuración** (T001 a T003). Criterio: `uv sync` y `import pricerange` funcionan.
- [ ] **Carga, validación, enmascarado y split** (T004 a T007). Criterio: pruebas de fuga pasan.
- [ ] **Notebooks 01 a 05 ejecutados** (T008 a T016). Criterio: se ejecutan de principio a fin con conclusiones.
- [ ] **Entrenamiento e inferencia por comando** (T017 a T024). Criterio: quickstart en clon limpio.
- [ ] **Regla de revisión y marco de decisión** (T025, T026).
- [ ] **Monitoreo PSI/CSI/desempeño** (T027, T028).
- [ ] **Interfaz Streamlit y paridad con el comando** (T029, T030).
- [ ] **CI y publicación de artefactos** (T031 a T033). Criterio: pruebas corren en GitHub; publicación omitida sin variables.
- [ ] **Diagramas, literatura, informe y presentación** (T034 a T037).

## Pendientes (siguiente iteración)
- [ ] **Aprobar y desplegar `infra/cloudformation.yaml`** (bucket privado, rol OIDC, alerta de presupuesto). Requiere aprobación explícita. P3.
- [ ] **Verificar `deploy.yml` y `ci.yml` en GitHub** (versiones de las acciones y omisión sin variables). P3.
- [ ] **Confirmar la regla de revisión con precios reales** (SC-004 solo se verificó fuera de fold). P2.
- [ ] **Validar costos del error y capacidad de revisión con negocio.** P2.
- [ ] **Escritor de predicciones en Parquet particionado** (`scoring_date`, `model_version`); hoy el comando escribe CSV. P2.
- [ ] **Mejorar calibración (isotónica) y señal de incertidumbre.** P2.
- [ ] **Capturar el precio exacto de venta.** P1 de negocio.
- [ ] **Reentrenar con 100% de los datos y validar con fecha de corte.** P2.
- [ ] **Verificar la referencia Geerts et al. (doi 10.1007/s41060-024-00682-y).** P3.
- [ ] **Revisar el nombre del proyecto en `pyproject.toml`**: contiene el nombre de una empresa y la constitución pide no incluirlo en el repositorio público. P1.
