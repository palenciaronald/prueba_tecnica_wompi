# C4 nivel 3: componentes del paquete `pricerange`

Todos los componentes están implementados y probados en local (`src/pricerange`). En la nube correrían dentro del contenedor de
inferencia y del de monitoreo (ver `containers.md`), que están diseñados y no desplegados.

```mermaid
flowchart LR
  cli["cli.py<br/>train, predict, evaluate, monitor"]
  ui["ui.py + app/streamlit_app.py<br/>interfaz web"]
  pred["predict.py<br/>predict_frame (única inferencia)"]
  data["data/<br/>load, validate_frame, masking, split"]
  feat["features/<br/>FeatureBuilder (geo, ratios, señales, texto)"]
  model["modeling/<br/>registry, ordinal, tournament, tuning, train"]
  ev["evaluation/<br/>metrics, final"]
  dec["decision/<br/>review_flags, analysis"]
  mon["monitoring/<br/>drift (PSI, CSI), run"]
  cfg[("config/*.yaml<br/>datos, modelo, decisión, monitoreo")]
  art[("models/<br/>model.joblib, metadata.json")]
  cli --> pred
  ui --> pred
  pred --> data
  pred --> dec
  pred --> art
  model --> feat
  model --> data
  model --> ev
  model --> art
  cli --> model
  cli --> mon
  mon --> art
  data --> cfg
  dec --> cfg
  mon --> cfg
  model --> cfg
```

Reglas: dependencias en un solo sentido (data → features → modeling → evaluation → decision y monitoring). La validación de esquema
ocurre en `predict_frame` antes de transformar. El enmascarado de montos ocurre dentro de `FeatureBuilder`, por lo que lo aplican por
igual el entrenamiento y la inferencia.
