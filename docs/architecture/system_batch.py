"""Source of docs/architecture/system_batch.pdf (one page). Run: uv run python docs/architecture/system_batch.py

Layout rule: the arrows never cross. Lanes 1 and 4 flow left to right, lanes 2 and 3 flow right to left, and every vertical
arrow connects boxes of the same column.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("system_batch.pdf")
fig, ax = plt.subplots(figsize=(16.5, 11.7))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

COL = {"data": "#DCE9F7", "compute": "#FDE9C9", "store": "#DDF0DD", "mon": "#F8DADA", "ci": "#E8E0F3", "user": "#F0F0F0"}
X = [2, 21, 40, 59, 78]          # left edge of the five columns
W = 17.5                          # box width
LANE_Y = {1: 71, 2: 49, 3: 27, 4: 6}   # bottom edge of each lane's boxes
H = 11


def box(col, lane, text, kind="compute", designed=False, bold=False, size=8.6):
    x, y = X[col], LANE_Y[lane]
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.25,rounding_size=0.8", fc=COL[kind], ec="#333333",
                                lw=1.4, ls="--" if designed else "-", zorder=3))
    ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", zorder=4)


def hline(c1, c2, lane, text=""):
    """Horizontal arrow from the box of column c1 to the box of column c2 in the same lane."""
    y = LANE_Y[lane] + H / 2
    x1 = X[c1] + (W if c2 > c1 else 0) + (0.4 if c2 > c1 else -0.4)
    x2 = X[c2] + (0 if c2 > c1 else W) + (-0.4 if c2 > c1 else 0.4)
    ax.annotate("", zorder=5, xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", lw=1.6, color="#222222"))
    if text:
        ax.text((x1 + x2) / 2, y + 1.2, text, fontsize=7.2, ha="center", color="#222222")


def vline(col, lane_from, lane_to, text=""):
    """Vertical arrow between the boxes of the same column (lane 1 is the top lane)."""
    x = X[col] + W / 2
    down = lane_to > lane_from
    y1 = LANE_Y[lane_from] - 0.4 if down else LANE_Y[lane_from] + H + 0.4
    y2 = LANE_Y[lane_to] + H + 0.4 if down else LANE_Y[lane_to] - 0.4
    ax.annotate("", zorder=5, xy=(x, y2), xytext=(x, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#222222"))
    if text:
        ax.text(x + 1, (y1 + y2) / 2, text, fontsize=7.2, ha="left", va="center", color="#222222")


ax.text(50, 98, "Sistema batch semanal de estimación de rango de precio (priceRange)", ha="center", fontsize=17, fontweight="bold")
ax.text(50, 95.2, "Diseño objetivo en AWS. Desplegado hoy en AWS: nada. En el repositorio todo el flujo corre en local "
        "(carpetas que imitan S3, DuckDB y Airflow).", ha="center", fontsize=10, color="#444444")

# Orchestration bar
ax.add_patch(FancyBboxPatch((2, 87.5), 93.5, 5, boxstyle="round,pad=0.2,rounding_size=0.8", fc=COL["compute"], ec="#333333", lw=1.4, ls="--"))
ax.text(48.75, 90, "Orquestación: Amazon MWAA (Airflow). DAG score_weekly (cada semana: ingesta, dbt staging, predicción, dbt marts, monitoreo) y "
        "DAG retrain (con aprobación manual)\nLocal: pipeline/dags y `airflow dags test` en un entorno aparte", ha="center", va="center", fontsize=9)

for lane, title in ((1, "1. Ingesta y calidad (cada semana)"), (2, "2. Predicción y curado (consulta eficiente)"),
                    (3, "3. Monitoreo: ¿el modelo sigue sirviendo? El precio real llega semanas después"),
                    (4, "4. Reentrenamiento con aprobación manual")):
    ax.text(2, LANE_Y[lane] + H + 1.6, title, fontsize=10.5, fontweight="bold")

# Lane 1: left -> right
box(0, 1, "Plataforma inmobiliaria\nlote semanal de inmuebles\nnuevos o actualizados", "data")
box(1, 1, "S3 raw\nraw/ingest_date=AAAA-MM-DD/\n(local: lake/raw)", "store")
box(2, 1, "dbt staging + pruebas de calidad\n(Athena; local: DuckDB)\nuid, tipos, rangos posibles", "compute", bold=True)
box(3, 1, "S3 staging (Parquet)\nlote validado\n(local: lake/staging)", "store")
box(4, 1, "CI/CD: GitHub Actions\nOIDC, sin llaves\npruebas y publicación del modelo", "ci")
hline(0, 1, 1)
hline(1, 2, 1)
hline(2, 3, 1)

# Lane 2: right -> left
box(4, 2, "Registro de modelos\nalias champion, versión,\nmétricas y ficha (MLflow + S3)", "store")
box(3, 2, "Inferencia batch\nsrc/pricerange predict\n(ECS o SageMaker Processing)", "compute", bold=True)
box(2, 2, "S3 predicciones (Parquet)\nscoring_date=AAAA-MM-DD/\nmodel_version=X/", "store", bold=True)
box(1, 2, "dbt marts: predicción, revisión\ny precio real (último scoring\nanterior a la venta)", "compute")
box(0, 2, "Glue Catalog + Athena\nBI, analistas y negocio\nconsultan en SQL", "user", designed=True)
vline(3, 1, 2, "lote validado")
vline(4, 1, 2, "publica versión")
hline(4, 3, 2)
hline(3, 2, 2)
hline(2, 1, 2)
hline(1, 0, 2)

# Lane 3: right -> left
box(3, 3, "S3 precios reales\nuid, rango, fecha de venta\n(llegan semanas después)", "data")
box(2, 3, "Monitoreo: PSI de predicciones,\nCSI de variables y desempeño\n+ muestra de auditoría (5%)", "mon", bold=True)
box(1, 3, "Alertas (SNS, correo)\nlocal: informe JSON con\nla acción recomendada", "mon", designed=True)
box(0, 3, "Ciencia de datos y negocio\ndecide: vigilar, corregir\nla ingesta o reentrenar", "user")
vline(2, 2, 3, "predicciones")
hline(3, 2, 3)
hline(2, 1, 3)
hline(1, 0, 3)

# Lane 4: left -> right
box(0, 4, "DAG retrain\nentrenar candidato\ncon datos recientes", "compute")
box(1, 4, "Comparar con el champion\ncosto por 1.000 inmuebles\ny kappa (validación cruzada)", "compute")
box(2, 4, "APROBACIÓN MANUAL\nsin aprobación no se\npromueve el modelo", "user", bold=True)
box(3, 4, "Registrar candidato\ny mover el alias champion", "compute")
vline(0, 3, 4, "alerta")
hline(0, 1, 4)
hline(1, 2, 4)
hline(2, 3, 4)
# the promoted model goes back to the registry (lane 2, same column as lane 4's last box is column 3; use a bracket via column 4)
hline(3, 4, 4)
box(4, 4, "Nueva versión en el\nregistro de modelos", "store")
x = X[4] + W / 2
ax.annotate("", zorder=5, xy=(x, LANE_Y[2] - 0.4), xytext=(x, LANE_Y[4] + H + 0.4), arrowprops=dict(arrowstyle="->", lw=1.6, color="#222222"))
ax.text(x + 1, 38, "el próximo scoring usa el nuevo champion", fontsize=7.2, ha="left", va="center")

# Assumptions
ax.add_patch(FancyBboxPatch((2, 0.6), 93.5, 3.6, boxstyle="round,pad=0.2,rounding_size=0.6", fc="#FFFBE6", ec="#999999", lw=1))
ax.text(48.75, 2.4, "Supuestos: lote semanal de 1.000 a 10.000 inmuebles (CSV de ~0,6 a ~6 MB); precio real con rezago de 2 a 6 semanas; capacidad de revisión de 30% "
        "del lote; costos de revisar y de fallar supuestos (config/business.yaml).\n"
        "Borde continuo: existe en el repositorio y corre en local. Borde punteado: solo diseñado en AWS. Equipos: BI, análisis de datos, negocio y ciencia de datos.",
        ha="center", va="center", fontsize=8.2)

fig.savefig(OUT, format="pdf", bbox_inches="tight")
print("written", OUT)
