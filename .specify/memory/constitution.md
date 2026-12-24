# Constitution: clasificación de priceRange

## Core Principles

### I. Lo obligatorio primero
El alcance se entrega por niveles y no se avanza sin cerrar el anterior.

1. **Obligatorio (enunciado):** notebook ejecutado, `src/`, modelo en `models/`,
   `pyproject.toml` y `uv.lock`, comandos de entrenamiento e inferencia, README con sus
   8 secciones y diagrama batch en PDF de una página.
2. **Diferenciadores:** marco de decisión, monitoreo, Streamlit, CI con tests, informe
   técnico y presentación.
3. **Extra:** diagramas de contenedores y componentes, CD e infraestructura como código.

Razón: un extra no compensa un requisito que no corre.

### II. Sin leakage (NO NEGOCIABLE)
- El 20% de test, estratificado y con semilla 42, MUST usarse solo en la evaluación final.
- Todo lo que aprende de los datos MUST ajustarse dentro de cada fold de entrenamiento.
- Los montos de precio en `description` MUST enmascararse, y `uid` no es predictor.
- Los tests automatizados MUST cubrir estas reglas.

### III. Clasificación multiclase ordinal
- El objetivo son 5 rangos ordenados; la evaluación MUST incluir métricas que castiguen
  la distancia del error (kappa cuadrático, error en rangos) y el recall por rango.
- Todo modelo MUST compararse contra baselines con los mismos folds.
- LightGBM es el candidato principal, no el ganador: se confirma con la evidencia.
- La salida para negocio MUST incluir un umbral de confianza que separe los inmuebles de
  revisión detallada de los que se gestionan con la estimación. Las probabilidades MUST
  revisarse en calibración antes de fijarlo, y los costos supuestos MUST declararse.

### IV. Reproducible en un entorno limpio
- Las instrucciones del README MUST funcionar desde un clon nuevo con `uv`.
- Semilla 42. El entrenamiento MUST ir del CSV crudo al artefacto con un solo comando.
- El artefacto MUST guardar metadata: versión, fecha, parámetros, features y métricas.
- El notebook MUST ejecutarse de principio a fin y conservar sus salidas.

### V. Código mantenible, una sola inferencia
- El comportamiento configurable (rutas, parámetros, umbrales) MUST vivir fuera del código.
- El comando de inferencia (CSV de entrada y ruta de salida; `uid` y clase predicha) es
  obligatorio. Streamlit MUST usar la misma función, sin reimplementar transformaciones.
- La entrada MUST validarse contra el esquema antes de predecir.

### VI. Operable en producción
- Arquitectura en AWS con tres diagramas C4: contexto, contenedores y componentes.
- El diseño objetivo usa los servicios que se requieran, aunque sean de pago. Se
  despliega una parte dentro de la capa gratuita (como mínimo, GitHub Actions publicando
  los artefactos en S3), y los diagramas MUST distinguir lo desplegado de lo diseñado.
- GitHub Actions MUST autenticarse en AWS por OIDC, sin llaves almacenadas, con permisos
  mínimos. El bucket MUST ser privado y la cuenta MUST tener una alerta de presupuesto.
- No se crea ningún recurso en la nube sin aprobación explícita.
- El monitoreo MUST cubrir PSI de predicciones, CSI de variables y desempeño real cuando
  lleguen los precios, cruzando por `uid` y fecha de scoring, con reglas de acción.
- Las predicciones MUST guardarse particionadas por fecha y con versión del modelo.

### VII. Honestidad y negocio
- Cada resultado MUST conectarse con la decisión que afecta.
- Limitaciones y resultados desfavorables MUST reportarse.
- La revisión de literatura MUST citar solo referencias verificadas.
- El uso de IA generativa MUST declararse en el README: herramienta, tipo y flujo.

## Restricciones técnicas y de publicación

- Python 3.12 y `uv`. CI/CD en GitHub Actions; seguimiento en GitHub Issues.
- Sin Databricks.
- El repositorio es público: MUST NOT incluir datos, secretos, el material de la prueba
  ni nombres internos de ninguna empresa. Las salidas del notebook MUST revisarse para
  que no publiquen datos fila a fila.
- Código en inglés; documentación e informes en español.

## Flujo de trabajo y entregables

- Spec Kit: specify → clarify → plan → tasks → implement.
- Fases de ciencia de datos con los agentes de `.claude/agents/`, en secuencia y con
  aprobación humana entre fases. En la primera iteración el autor
  autoriza correrlas seguidas; MUST detenerse ante un NO-GO y revisar resultados al final.
- Entregables: repositorio público, informe técnico (resultados, literatura y marco de
  actuación), presentación de máximo 5 diapositivas y demo en Streamlit.
- Fecha de entrega: 2026-12-29.

## Governance

Esta constitution prevalece sobre las demás guías del repositorio. Un cambio requiere
aprobación del autor y sube la versión: MAJOR si quita o redefine un principio, MINOR si
añade uno y PATCH si solo aclara. Cada plan y revisión MUST verificar su cumplimiento.

**Version**: 1.0.1 | **Ratified**: 2026-12-24 | **Last Amended**: 2026-12-24
