# Feature Specification: Primera iteración de punta a punta de priceRange

**Feature Branch**: `feature/ronald`
**Created**: 2026-12-24
**Status**: Draft
**Input**: Enunciado en `docs/enunciado/` y acuerdos de la constitution.

## User Scenarios & Testing

### User Story 1 - Entrenar y predecir desde un clon limpio (Priority: P1)
Otro equipo clona el repositorio, coloca el CSV de entrenamiento en `data/raw/`, entrena con un
comando y genera predicciones para un lote con otro.

**Why this priority**: es el requisito obligatorio de la prueba.
**Independent Test**: en un clon nuevo, seguir solo el README.

**Acceptance Scenarios**:
1. **Given** el CSV crudo, **When** se ejecuta el entrenamiento, **Then** queda el artefacto y su
   metadata en `models/`.
2. **Given** un CSV con el mismo esquema sin `priceRange`, **When** se ejecuta la inferencia con ruta
   de entrada y de salida, **Then** la salida tiene `uid` y la clase predicha de cada registro.
3. **Given** un CSV sin una columna requerida, **When** se ejecuta la inferencia, **Then** falla con un
   mensaje que la nombra y no escribe salida.

### User Story 2 - Entender cómo se eligió el modelo (Priority: P1)
El evaluador lee los notebooks ejecutados y sigue hallazgos, torneo, selección y evaluación final.

**Independent Test**: los notebooks se ejecutan de principio a fin y conservan salidas y conclusiones.

**Acceptance Scenarios**:
1. **Given** el torneo, **When** se revisa la tabla, **Then** todos los candidatos usan los mismos folds
   y aparecen los baselines, los resultados malos y la razón de la selección.
2. **Given** la evaluación final, **When** se revisa, **Then** el test se usó una sola vez.

### User Story 3 - Decidir qué inmuebles revisar (Priority: P2)
El analista recibe cada predicción con su confianza y una marca de revisión detallada.

**Acceptance Scenarios**:
1. **Given** un lote, **When** se predice, **Then** se marcan para revisión los predichos en el rango más
   alto y los de menor confianza, hasta la capacidad configurada.

### User Story 4 - Usar el modelo en una interfaz (Priority: P2)
El usuario carga un CSV o llena un registro nuevo y ve o descarga las predicciones.

**Acceptance Scenarios**:
1. **Given** el mismo lote, **When** se usa la interfaz y el comando, **Then** las predicciones coinciden.

### User Story 5 - Saber si el modelo sigue sirviendo (Priority: P2)
El equipo compara cada lote con el entrenamiento y, al llegar los precios reales, mide el desempeño.

**Acceptance Scenarios**:
1. **Given** un lote alterado artificialmente, **When** corre el monitoreo, **Then** levanta alerta.
2. **Given** predicciones y precios reales, **When** corre, **Then** reporta acierto y kappa por lote.

### User Story 6 - Publicar al integrar en main (Priority: P3)
Al hacer merge a `main`, las pruebas corren y los artefactos quedan versionados en la nube.

**Acceptance Scenarios**:
1. **Given** la nube sin configurar, **When** corre el flujo, **Then** las pruebas corren y la
   publicación se omite sin fallar.

### Edge Cases
- `description` vacía; categorías y ciudades no vistas; valores atípicos de lote; lote vacío;
  `uid` duplicado; montos de precio escritos en el anuncio.

## Requirements

### Functional Requirements
- **FR-001**: Entrenar de CSV crudo a artefacto con un solo comando, con semilla 42.
- **FR-002**: Inferir con un comando que recibe ruta de entrada y de salida.
- **FR-003**: Validar el esquema de entrada antes de predecir.
- **FR-004**: Apartar 20% estratificado como test y usarlo una sola vez.
- **FR-005**: Enmascarar montos en la descripción y excluir `uid` de los predictores.
- **FR-006**: Ejecutar un torneo con baselines, modelos lineales, árboles, boosting, variantes
  ordinales, multinomiales y regresión redondeada, con y sin texto, con búsqueda de hiperparámetros.
- **FR-007**: Reportar acierto, acierto ±1, error en rangos, kappa cuadrático, F1 macro, recall por
  rango, calibración y resultados por segmento.
- **FR-008**: Marcar revisión detallada según rango predicho y confianza, con capacidad configurable.
- **FR-009**: Ofrecer interfaz de carga por archivo y por registro, con la misma lógica del comando.
- **FR-010**: Calcular estabilidad de predicciones y variables y desempeño con etiquetas rezagadas.
- **FR-011**: Probar y publicar artefactos al integrar en `main`, sin credenciales almacenadas.
- **FR-012**: Entregar tres diagramas de arquitectura; el de sistema batch en PDF de una página.
- **FR-013**: Entregar README con las 8 secciones, informe técnico con literatura verificada y marco de
  actuación, y presentación de máximo 5 diapositivas.
- **FR-014**: No versionar datos, secretos ni el material de la prueba.

### Key Entities
- **Inmueble**: registro identificado por `uid` con atributos, ubicación y descripción.
- **Predicción**: `uid`, clase, probabilidad por rango, confianza, marca de revisión, fecha de
  scoring y versión del modelo.
- **Resultado real**: `uid`, rango observado y fecha de formalización.
- **Modelo**: artefacto, versión, parámetros, variables y métricas.

## Success Criteria

- **SC-001**: Un clon limpio entrena y predice siguiendo solo el README.
- **SC-002**: En validación cruzada, el modelo elegido logra kappa cuadrático ≥ 0,78, acierto ≥ 60% y
  acierto ±1 rango ≥ 93%. Son pisos tomados del exploratorio.
- **SC-003**: El test confirma la validación cruzada con una diferencia de kappa menor a 0,03; si no,
  se reporta y se explica.
- **SC-004**: Los inmuebles sin revisión aciertan más que el promedio general.
- **SC-005**: Comando e interfaz coinciden en el 100% de los registros.
- **SC-006**: Un lote de 10.000 inmuebles se predice en menos de 5 minutos en un portátil.

## Assumptions
- Sobrestimar y subestimar cuestan igual; el costo crece con la distancia en rangos.
- Capacidad de revisión: 30% del lote. Incluye primero el rango `650000+` y luego la menor confianza.
- Lote semanal; el precio real llega semanas después.
- Sin fecha en los datos, el split es estratificado y no temporal; es una limitación.
- No se usan fuentes externas de precios.
