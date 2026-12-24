"""Source of docs/architecture/system_batch.pdf (one page). Run: uv run python docs/architecture/system_batch.py"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).with_name("system_batch.pdf")
fig, ax = plt.subplots(figsize=(16.5, 11.7))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

COL = {"data": "#DCE9F7", "compute": "#FDE9C9", "store": "#DDF0DD", "mon": "#F8DADA", "ci": "#E8E0F3", "user": "#F5F5F5"}


def box(x, y, w, h, text, kind="compute", planned=True, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=COL[kind],
                                ec="#333333", lw=1.4, ls="--" if planned else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2, text="", dashed=False, color="#333333", off=(0, 1.0)):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=color, ls="--" if dashed else "-"))
    if text:
        ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], text, fontsize=8, ha="center", color=color)


ax.text(50, 97.5, "Sistema batch semanal de estimación de rango de precio (priceRange)", ha="center", fontsize=17,
        fontweight="bold")
ax.text(50, 94.5, "Diseño objetivo en AWS. Línea punteada: diseñado, no desplegado. Línea continua: ver leyenda.",
        ha="center", fontsize=10.5, color="#444444")

# Lane titles
ax.text(2, 89, "1. Ingesta semanal", fontsize=11, fontweight="bold")
ax.text(2, 62, "2. Predicción batch y consulta", fontsize=11, fontweight="bold")
ax.text(2, 35, "3. Monitoreo: ¿el modelo sigue sirviendo? (precio real llega semanas después)", fontsize=11, fontweight="bold")

# Lane 1
box(2, 79, 14, 8, "Plataforma inmobiliaria\n(inmuebles nuevos o\nactualizados)", "data")
box(21, 79, 15, 8, "S3 raw\ns3://.../raw/ingest_date=AAAA-MM-DD/\n(CSV del lote)", "store", size=8.5)
box(41, 79, 15, 8, "EventBridge Scheduler\n(1 vez por semana)", "compute")
box(61, 79, 17, 8, "Step Functions\nvalidar esquema -> predecir ->\nregistrar -> avisar", "compute", bold=True)
box(83, 79, 15, 8, "CI/CD: GitHub Actions\n(OIDC, sin llaves)\ntests + publicar modelo", "ci", planned=False, size=9)
arrow(16, 83, 21, 83)
arrow(36, 83, 41, 83)
arrow(56, 83, 61, 83)

# Lane 2
box(2, 52, 17, 8, "Registro de modelos\ns3://.../models/<versión>/\nmodel.joblib + metadata.json", "store",
    planned=False, size=8.5)
box(24, 52, 17, 8, "Cómputo de inferencia\n(SageMaker Processing o\nBatch Transform) = src/pricerange", "compute",
    size=8.5)
box(46, 52, 20, 8, "S3 predicciones (Parquet)\nscoring_date=AAAA-MM-DD/model_version=X/\nuid, clase, p_0..p_4, confianza, revisión", "store",
    size=8.2, bold=True)
box(71, 52, 12, 8, "Glue Data Catalog\n(tabla particionada)", "store", size=8.5)
box(86, 52, 12, 8, "Athena", "compute")
box(71, 40.5, 27, 7, "Consumo: BI (QuickSight), analistas (SQL), negocio\n(lista de inmuebles a revisión en detalle)", "user", size=8.8)
arrow(66, 83, 33, 60, "", dashed=True)
arrow(19, 56, 24, 56)
arrow(41, 56, 46, 56)
arrow(66, 56, 71, 56)
arrow(83, 56, 86, 56)
arrow(92, 52, 92, 47.5)
arrow(36, 79, 33, 60.5, "lee lote", dashed=True, off=(-4, 0))
arrow(90.5, 79, 10.5, 60.5, "publica versión", dashed=True, color="#6a4fa3", off=(30, 11))

# Lane 3
box(2, 22, 17, 8, "Precios reales\n(venta formalizada,\nrezago de semanas)", "data")
box(24, 22, 17, 8, "S3 reales\nuid, priceRange real,\nfecha de venta", "store")
box(46, 22, 20, 8, "Job de monitoreo semanal\nPSI de predicciones, CSI de variables\ncruce por uid + scoring_date: acierto, kappa", "mon",
    size=8.4, bold=True)
box(71, 22, 12, 8, "S3 reportes\nmonitoring/\nfecha.json", "store", size=8.5)
box(86, 22, 12, 8, "CloudWatch + SNS\nalertas", "mon", size=9)
arrow(19, 26, 24, 26)
arrow(41, 26, 46, 26)
arrow(66, 26, 71, 26)
arrow(83, 26, 86, 26)
arrow(56, 52, 56, 30.5, "predicciones del lote", dashed=True, off=(9, 0))
box(46, 8, 24, 8, "Reentrenamiento (SageMaker Training)\nsi PSI/CSI > 0,25 o kappa < 0,70\n-> nueva versión + aprobación humana", "compute",
    size=8.4)
arrow(92, 22, 70, 14, "dispara", dashed=True, off=(2, 2.5))
arrow(46, 12, 10, 51.5, "nueva versión", dashed=True, off=(-8, -1))

# Assumptions
ax.add_patch(FancyBboxPatch((2, 1.5), 40, 17, boxstyle="round,pad=0.25", fc="#FFFBE6", ec="#9a8c00", lw=1.2))
ax.text(3, 17, "Supuestos", fontsize=10.5, fontweight="bold")
ax.text(3, 2.6, "- Lote semanal de ~10.000 inmuebles; ~25 MB de CSV por lote.\n"
                "- Precio real con rezago de 4 a 8 semanas (supuesto).\n"
                "- Equipos: ciencia de datos (modelo y monitoreo), BI y\n"
                "  análisis (consulta en Athena), negocio (revisión).\n"
                "- Capacidad de revisión: 30% del lote. Umbrales de\n"
                "  alerta y capacidad viven en archivos de configuración.\n"
                "- Costo del error simétrico y creciente con la distancia.",
        fontsize=8.6, va="bottom", linespacing=1.35)

# Legend
ax.add_patch(FancyBboxPatch((73, 1.5), 25, 15, boxstyle="round,pad=0.25", fc="white", ec="#999999", lw=1))
ax.text(74, 15, "Leyenda", fontsize=10.5, fontweight="bold")
ax.add_patch(FancyBboxPatch((74, 11.3), 4, 2, boxstyle="round,pad=0.1", fc="white", ec="#333", lw=1.4, ls="-"))
ax.text(79.5, 12.3, "Previsto desplegar en capa gratuita:\nGitHub Actions + S3 (plantilla en infra/,\nsin desplegar hasta aprobación)", va="center",
        fontsize=7.8)
ax.add_patch(FancyBboxPatch((74, 5.3), 4, 2, boxstyle="round,pad=0.1", fc="white", ec="#333", lw=1.4, ls="--"))
ax.text(79.5, 6.3, "Diseñado, no desplegado (servicios de pago)", va="center", fontsize=7.8)
ax.text(74, 2.6, "Colores: azul datos, naranja cómputo, verde\nalmacenamiento, rojo monitoreo, morado CI/CD", fontsize=7.6)

fig.savefig(OUT, format="pdf", bbox_inches="tight")
print("written", OUT)
