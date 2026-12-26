# Seguimiento de modelos (MLflow local)

Cada ensayo del torneo (notebook 05) y de la optimización (notebook 06) queda registrado con sus parámetros efectivos, sus
métricas por fold, el costo de negocio, el commit y una huella de los datos (un hash de la lista de `uid`; nunca filas).

| Archivo | Qué es | ¿Se versiona? |
|---|---|---|
| `mlflow.db` | Base SQLite con ensayos, métricas y registro de modelos | No (se regenera) |
| `mlartifacts/` | Artefactos de los ensayos | No |
| `champion.json` | Constancia del modelo vigente (versión, alias, métricas, huella) | Sí |
| `runs.csv` | Resumen de los ensayos del torneo y de la optimización (sin filas de datos) | Sí |

## Cómo verlo

```bash
uv sync --group tracking
uv run mlflow ui --backend-store-uri sqlite:///tracking/mlflow.db --port 5001
```

Se abre en <http://127.0.0.1:5001>, sin usuario ni contraseña. Experimentos: `pricerange-torneo` (modelos con parámetros por defecto),
`pricerange-optimizacion` (Optuna, con un ensayo anidado por intento) y el modelo registrado `pricerange` con el alias `champion`.

## Para regenerarlo

Ejecutar en orden los notebooks 05, 06, 07 y 08. Entrenar y predecir **no** necesitan MLflow: `uv sync` sin el grupo `tracking`
alcanza para `train` y `predict`.
