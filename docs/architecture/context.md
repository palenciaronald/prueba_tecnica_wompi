# C4 nivel 1: contexto del sistema

Estado de cada elemento: **diseñado** (no existe en la nube) o **en el repositorio** (código o plantilla que existe, pero no se ha desplegado).
A la fecha no se ha creado ningún recurso en AWS: la creación requiere aprobación explícita.

```mermaid
flowchart LR
  plat["Plataforma inmobiliaria<br/>[sistema externo]<br/>envía el lote semanal y, semanas después, el precio real"]
  sys["Sistema de estimación de rango de precio<br/>[este sistema, AWS]<br/>predice, guarda, monitorea y reentrena"]
  ds["Ciencia de datos<br/>[equipo]<br/>mantiene modelo y monitoreo"]
  bi["BI y análisis de datos<br/>[equipo]<br/>consulta predicciones en SQL y reportes"]
  neg["Negocio<br/>[equipo]<br/>revisa los inmuebles marcados"]
  gh["GitHub<br/>[sistema externo]<br/>código, pruebas y publicación de artefactos"]
  plat -->|"lote CSV semanal; precios reales"| sys
  sys -->|"predicciones y alertas"| bi
  sys -->|"lista de revisión detallada"| neg
  sys -->|"alertas de deriva y desempeño"| ds
  gh -->|"publica versión del modelo (OIDC)"| sys
```

| Elemento | Estado |
|---|---|
| Sistema de estimación en AWS | Diseñado (plantilla en `infra/cloudformation.yaml`, sin desplegar) |
| GitHub Actions (`ci.yml`, `deploy.yml`) | En el repositorio; la publicación se omite si faltan las variables |
| Interfaz, comandos, dbt, DAGs y MLflow | Implementados y probados en local |

Supuestos: lote semanal de 1.000 a 10.000 inmuebles (CSV de ~0,6 a ~6 MB); precio real con rezago de 2 a 6 semanas; capacidad de revisión del 30%.
