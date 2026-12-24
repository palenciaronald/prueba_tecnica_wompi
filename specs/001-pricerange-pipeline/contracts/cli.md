# Contrato de comandos
- `train --data data/raw/challenge_train.csv` → `models/model.joblib`, `models/metadata.json`.
- `predict --input <csv> --output <csv>` → columnas obligatorias `uid,priceRange`; adicionales
  `p_0..p_4,confidence,needs_review,model_version,scoring_date`. Código ≠ 0 y sin salida si el
  esquema es inválido.
- `evaluate` → métricas sobre el test apartado.
- `monitor --predictions <csv> [--actuals <csv>]` → `reports/monitoring/<fecha>.json` con PSI, CSI,
  alertas y, si hay reales, acierto y kappa.
- La interfaz llama a la misma función `pricerange.predict.predict_frame`.
