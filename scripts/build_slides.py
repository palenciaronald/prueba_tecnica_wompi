"""Build reports/slides.pdf: 7 slides plus 5 annexes.

The cover is added only if docs/enunciado/portada.png exists (page 1 of the statement, not versioned).
Result figures are read from reports/artifacts/ and config/business.yaml.
The annex diagram image comes from the architecture PDF:
pdftoppm -r 220 -png -singlefile docs/architecture/aws_produccion.pdf reports/figures/arquitectura_aws

Run: uv run python scripts/build_slides.py
"""

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
ARTIFACTS = REPORTS / "artifacts"

DARK, LIGHT, PALE, INK, MUTED, WARN = "#01845C", "#AAEBA9", "#EEFAEE", "#1C2B26", "#5F6F69", "#B4542D"
W, H = 13.333, 7.5
MAIN = 7
APP = "https://precioinmuebles.streamlit.app/"

results = json.loads((ARTIFACTS / "test_results.json").read_text(encoding="utf-8"))
cv, test = results["cv_metrics"], results["test_metrics"]
policies = {p["politica"]: p for p in results["policies_dev_oof"]}
money = yaml.safe_load((ROOT / "config" / "business.yaml").read_text(encoding="utf-8"))["money_example"]

RANDOM = policies["revisar al azar"]["costo_por_1000"]
NONE = policies["no revisar nada"]["costo_por_1000"]
BEST = policies["regla de costo esperado"]["costo_por_1000"]
SAVED = RANDOM - BEST
REDUCTION = SAVED / RANDOM * 100


def es(value, decimals=0):
    """Spanish number format."""
    return f"{value:,.{decimals}f}".replace(",", "¤").replace(".", ",").replace("¤", ".")


def yearly(review_cost):
    return SAVED / 1000 * money["batch_size"] * review_cost * money["batches_per_year"] / 1e6


# ---------------------------------------------------------------- drawing helpers (inches, origin bottom-left)
def new_slide(title, label):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, H - 1.15), W, 1.15, color=DARK))
    ax.add_patch(plt.Rectangle((0, H - 1.23), W, 0.08, color=LIGHT))
    ax.text(0.45, H - 0.575, title, color="white", fontsize=23, fontweight="bold", va="center")
    ax.text(W - 0.3, 0.2, label, ha="right", fontsize=10, color=MUTED)
    return fig, ax


def text(ax, x, y, s, size=15, width=None, color=INK, **kw):
    if width:
        s = "\n".join(textwrap.fill(line, width) for line in s.split("\n"))
    kw.setdefault("va", "top")
    ax.text(x, y, s, fontsize=size, color=color, linespacing=1.4, **kw)


def box(ax, x, y, w, h, fill=PALE, edge=DARK, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fill, ec=edge, lw=lw))


def card(ax, x, y, w, h, head, body, fill=PALE, edge=DARK, head_size=15, body_size=12.5, wrap=30, ink=INK):
    box(ax, x, y, w, h, fill, edge)
    text(ax, x + w / 2, y + h - 0.18, head, head_size, ha="center", fontweight="bold", color=ink)
    text(ax, x + w / 2, y + h - 0.62, body, body_size, wrap, ha="center", color=ink)


def arrow(ax, x0, y0, x1, y1, color=DARK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.8})


def takeaway(ax, s, y=0.45):
    box(ax, 0.45, y, W - 0.9, 0.72, fill=LIGHT, edge=LIGHT)
    text(ax, W / 2, y + 0.36, s, 15, ha="center", va="center", fontweight="bold")


def table(ax, x, y, widths, rows, height=0.46, size=13, bold_rows=()):
    """Draw rows downwards from y; the first row is the header."""
    for i, row in enumerate(rows):
        top = y - i * height
        fill = DARK if i == 0 else (LIGHT if i in bold_rows else (PALE if i % 2 else "white"))
        ax.add_patch(plt.Rectangle((x, top - height), sum(widths), height, fc=fill, ec="white", lw=1))
        left = x
        for j, (cell, w) in enumerate(zip(row, widths, strict=True)):
            ax.text(
                left + (0.12 if j == 0 else w / 2), top - height / 2, cell, va="center",
                ha="left" if j == 0 else "center", fontsize=size, color="white" if i == 0 else INK,
                fontweight="bold" if i == 0 or i in bold_rows else "normal",
            )  # fmt: skip
            left += w


def picture(fig, name, x, y, w, h, left=0.0):
    img = mpimg.imread(FIGURES / name)
    img = img[:, int(img.shape[1] * left):]  # "left" drops that share of the width (app sidebar)
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    iax = fig.add_axes([(x + (w - pw) / 2) / W, (y + (h - ph) / 2) / H, pw / W, ph / H])
    iax.imshow(img, interpolation="antialiased")
    iax.axis("off")


def bars(fig, x, y, w, h, labels, values, colors, fmt, xmax, size=13):
    bax = fig.add_axes([x / W, y / H, w / W, h / H])
    pos = range(len(labels))[::-1]
    bax.barh(list(pos), values, color=colors, height=0.66)
    for p, v in zip(pos, values, strict=True):
        bax.text(v + xmax * 0.012, p, fmt(v), va="center", fontsize=size, color=INK)
    bax.set_yticks(list(pos), labels, fontsize=size, color=INK)
    bax.set_xlim(0, xmax)
    bax.set_xticks([])
    bax.tick_params(length=0)
    for side in bax.spines.values():
        side.set_visible(False)
    return bax


# ---------------------------------------------------------------- slides
COVER = ROOT / "docs" / "enunciado" / "portada.png"  # local only: taken from page 1 of the statement


def cover():
    fig = plt.figure(figsize=(W, H))
    iax = fig.add_axes([0, 0, 1, 1])
    iax.imshow(mpimg.imread(COVER), aspect="auto")
    iax.axis("off")
    fig.text(0.5, 0.3, "Ronald Palencia", ha="center", va="center", fontsize=26, color="white")
    fig.text(0.5, 0.235, "Científico de Datos / ML Engineer", ha="center", va="center", fontsize=17, color=LIGHT)
    fig.text(0.5, 0.17, f"Aplicación en línea: {APP}", ha="center", va="center", fontsize=12, color="white", url=APP)
    return fig


def question():
    fig, ax = new_slide("No se trata de adivinar el precio, sino de decidir qué revisar", f"1/{MAIN}")
    for x, w, head in [(0.45, 5.6, "El problema en términos de negocio"), (6.35, 6.5, "El problema en términos matemáticos")]:
        box(ax, x, 1.75, w, 4.3, fill="white", edge=LIGHT, lw=2)
        text(ax, x + 0.25, 5.85, head, 16, fontweight="bold", color=DARK)
    points = [
        ("Llega el lote", "Cada semana entran inmuebles con sus características y descripción."),
        ("Hay que responder ya", "¿En cuál de 5 rangos de precio está cada uno? Hasta 250k, 250–350k, "
         "350–450k, 450–650k o más de 650k."),
        ("Capacidad limitada", "El equipo puede revisar como máximo el 30% del lote."),
        ("El precio llega tarde", "Semanas después se sabe cuánto se falló."),
    ]  # fmt: skip
    for n, (head, body) in enumerate(points):
        y = 5.3 - n * 0.9
        text(ax, 0.7, y, head, 13.5, fontweight="bold")
        text(ax, 0.7, y - 0.29, body, 12, 62)
    text(ax, 6.6, 5.3, "1. Estimar, con las características $X_i$ del inmueble $i$", 13)
    text(ax, 9.6, 4.7, r"$p_{ik} = P(Y_i = k \mid X_i),\quad k = 1,\ldots,5$", 18, ha="center", va="center")
    text(ax, 6.6, 4.3, "2. Decidir qué revisar ($r_i = 1$) en un lote de $N$ inmuebles", 13)
    text(ax, 9.6, 3.55, r"$\min_{r}\ \sum_{i=1}^{N}\ \left[\, r_i \cdot 1 + (1 - r_i)\, E_i \,\right]$", 20, ha="center",
         va="center")  # fmt: skip
    text(ax, 9.6, 2.85, r"sujeto a  $\sum_{i} r_i \leq 0{,}30\, N,\quad r_i \in \{0, 1\}$", 15, ha="center", va="center")
    text(ax, 6.6, 2.4, r"$E_i = \Sigma_k\, p_{ik}\, c(\hat{y}_i, k)$ es el costo esperado de aceptar la estimación $\hat{y}_i$."
         "\nRevisar cuesta 1.", 12)  # fmt: skip
    box(ax, 0.45, 0.5, W - 0.9, 1.0, fill=LIGHT, edge=LIGHT)
    text(ax, W / 2, 1.0, "¿Basta con la estimación o conviene revisar este inmueble,\n"
         "de modo que equivocarse y revisar cuesten lo menos posible?", 16, ha="center", va="center",
         fontweight="bold")  # fmt: skip
    return fig


def cost():
    fig, ax = new_slide("Equivocarse lejos cuesta mucho más que equivocarse cerca", f"2/{MAIN}")
    text(ax, 0.45, 5.9, "Costo de cada caso (1 = una revisión)", 15, fontweight="bold")
    table(ax, 0.45, 5.45, [3.5, 1.2], [
        ["Situación de un inmueble", "Costo"],
        ["Se revisa", "1"],
        ["No se revisa y se acierta", "0"],
        ["No se revisa y falla por un rango", "2"],
        ["No se revisa y falla por dos o más", "8"],
    ])  # fmt: skip
    text(ax, 6.0, 5.9, "Cuánto espero perder si acepto la estimación", 15, fontweight="bold")
    box(ax, 6.0, 4.55, 6.85, 0.9)
    text(ax, 9.42, 5.0, "costo esperado  =  Σ  P(rango real)  ×  costo del error", 17, ha="center", va="center")
    text(ax, 6.0, 4.25, "Ejemplo inventado. El modelo estima 450–650k:", 13)
    table(ax, 6.0, 3.9, [2.05, 0.96, 0.96, 0.96, 0.96, 0.96], [
        ["Rango real", "<250", "250–350", "350–450", "450–650", ">650"],
        ["Probabilidad", "0%", "2%", "10%", "82%", "6%"],
        ["Costo del error", "8", "8", "2", "0", "2"],
    ], height=0.42, size=12)  # fmt: skip
    text(ax, 6.0, 2.45, "0 + 0,02×8 + 0,10×2 + 0 + 0,06×2 ≈ 0,5.  Aceptar cuesta 0,5 y revisar cuesta 1: se mantiene la estimación.",
         13, 75)  # fmt: skip
    takeaway(ax, "Regla: revisar si el costo esperado supera 1, empezando por los más caros, hasta llenar el 30%.", 0.75)
    text(ax, 0.45, 0.5, "Los costos 1, 2 y 8 y el tope del 30% son supuestos para validar con negocio.", 11, color=MUTED)
    return fig


def solution():
    fig, ax = new_slide("La solución separa estimar de decidir", f"3/{MAIN}")
    for x, w, label in [(0.45, 6.2, "1. Estimar (modelo)"), (7.05, 5.8, "2. Decidir (regla de negocio)")]:
        box(ax, x, 2.25, w, 3.55, fill="white", edge=LIGHT, lw=2)
        text(ax, x + 0.25, 5.62, label, 16, fontweight="bold", color=DARK)
    card(ax, 0.7, 3.0, 1.7, 1.7, "Inmueble", "Ubicación, vivienda, colegios, texto", wrap=16, body_size=11.5)
    card(ax, 2.7, 3.0, 1.7, 1.7, "50 variables", "Mismo código al entrenar y al predecir", wrap=16, body_size=11.5)
    card(ax, 4.7, 3.0, 1.75, 1.7, "Probabilidad", "de cada uno de los 5 rangos, calibrada", wrap=16, body_size=11.5)
    card(ax, 7.3, 3.0, 1.7, 1.7, "Costo", "esperado de aceptar la estimación", wrap=16, body_size=11.5)
    card(ax, 9.35, 3.75, 3.25, 1.3, "Aceptar (70%)", "Sale directo con rango y confianza", wrap=30, body_size=11.5)
    card(ax, 9.35, 2.4, 3.25, 1.15, "Revisar (30%)", "Los de mayor costo esperado", wrap=30, body_size=11.5,
         fill=LIGHT)  # fmt: skip
    for x0, x1 in [(2.42, 2.68), (4.42, 4.68), (6.47, 7.28)]:
        arrow(ax, x0, 3.85, x1, 3.85)
    arrow(ax, 9.02, 4.0, 9.33, 4.4)
    arrow(ax, 9.02, 3.6, 9.33, 3.0)
    takeaway(ax, "Si cambian los costos o la capacidad, cambia la regla: el modelo no se vuelve a entrenar.", 0.85)
    text(ax, 0.45, 0.6, "Además, un 5% al azar de lo no revisado se audita para medir el error donde nadie mira.", 12,
         color=MUTED)  # fmt: skip
    ax.text(0.45, 0.28, f"Probar en línea: {APP}", fontsize=12, color=DARK, fontweight="bold", url=APP)
    return fig


def model():
    fig, ax = new_slide("De 14 variables y 18 modelos, a uno elegido por su costo", f"4/{MAIN}")
    text(ax, 0.45, 5.95, "Variables", 16, fontweight="bold", color=DARK)
    funnel = [("14", "originales", 3.0), ("53", "construidas: ratios,\ngeografía, texto", 3.0), ("50", "finales (3 descartadas)", 3.0)]
    for i, (n, label, w) in enumerate(funnel):
        y = 4.6 - i * 1.2
        box(ax, 0.45, y, w, 0.92, fill=LIGHT if i == 2 else PALE)
        text(ax, 0.9, y + 0.46, n, 24, va="center", ha="center", fontweight="bold", color=DARK)
        text(ax, 1.4, y + 0.46, label, 12, va="center")
        if i < 2:
            arrow(ax, 1.95, y - 0.02, 1.95, y - 0.26)
    text(ax, 3.95, 5.95, "Modelos", 16, fontweight="bold", color=DARK)
    stages = [
        ("18 variantes", "Referencias, lineales, bosques y boosting. Mismos datos, 5 particiones, parámetros por defecto."),
        ("3 optimizadas", "20 ensayos de Optuna cada una. La mejora no se sostuvo en datos que la búsqueda no vio."),
        ("1 elegido", "CatBoost ordinal, parámetros por defecto: el de menor costo."),
    ]
    for i, (head, body) in enumerate(stages):
        y = 4.3 - i * 1.6
        card(ax, 3.95, y, 4.2, 1.35, head, body, wrap=44, body_size=11.5, fill=LIGHT if i == 2 else PALE)
        if i < 2:
            arrow(ax, 6.05, y - 0.02, 6.05, y - 0.22)
    text(ax, 8.55, 5.95, "Modelo final", 16, fontweight="bold", color=DARK)
    table(ax, 8.55, 5.5, [2.75, 1.55], [
        ["Validación cruzada", "Valor"],
        ["Acierta el rango exacto", f"{es(cv['accuracy'] * 100)}%"],
        ["A un rango o menos", f"{es(cv['within1'] * 100)}%"],
        ["Kappa cuadrático", es(cv["qwk"], 2)],
        ["Error de calibración", es(cv["ece"], 3)],
        ["Costo por 1.000", es(results["cv_cost_per_1000"])],
    ])  # fmt: skip
    text(ax, 8.55, 2.45, f"En el 10% de prueba: {es(test['accuracy'] * 100)}% exacto y costo {es(results['test_cost_per_1000'])}. "
         "No es una prueba independiente: esas filas se vieron en una exploración inicial.", 12, 44, color=MUTED)  # fmt: skip
    return fig


def value():
    fig, ax = new_slide(f"Con la misma capacidad, elegir bien qué revisar ahorra un {es(REDUCTION)}%", f"5/{MAIN}")
    text(ax, 0.45, 5.95, "Costo por cada 1.000 inmuebles (menor es mejor)", 15, fontweight="bold")
    bars(fig, 3.35, 2.55, 3.9, 2.95,
         ["Modelo sin revisión", "Revisar 30% al azar", "Revisar por baja confianza", "Modelo + regla de costo"],
         [NONE, RANDOM, policies["regla de menor confianza"]["costo_por_1000"], BEST],
         [WARN, "#A9B5B0", LIGHT, DARK], es, 1180)  # fmt: skip
    text(ax, 0.45, 2.15, "El valor no está en aceptar todas las estimaciones, sino en usar el modelo para elegir "
         "qué 300 de cada 1.000 revisar.", 13.5, 62, fontweight="bold")  # fmt: skip
    for i, (big, small) in enumerate([
        (es(SAVED), "unidades menos de costo por cada 1.000, con las mismas revisiones"),
        (f"{es(yearly(money['review_cost_cop']))} M", f"COP al año en errores evitados, a {es(money['review_cost_cop'])} por revisión"),
    ]):
        y = 4.55 - i * 1.45
        box(ax, 8.1, y, 4.75, 1.25)
        text(ax, 8.35, y + 0.62, big, 34, va="center", fontweight="bold", color=DARK)
        text(ax, 10.55, y + 0.62, small, 12, 24, va="center")
    table(ax, 8.1, 2.8, [2.75, 2.0], [["Si revisar cuesta", "Ahorro al año"]] + [
        [f"{es(c)} COP", f"{es(yearly(c))} M"] for c in (20000, 50000, 100000)
    ], height=0.34, size=12, bold_rows=(2,))  # fmt: skip
    takeaway(ax, "Se pide: validar en un piloto el costo de revisar, el costo de equivocarse y la capacidad.", 0.5)
    text(ax, 0.45, 0.3, f"{money['batches_per_year']} lotes de {es(money['batch_size'])}. Supone que la revisión acierta. "
         "Revisar todo no cabe en la capacidad. La ventaja sobre la baja confianza no está demostrada.", 10.5,
         color=MUTED)  # fmt: skip
    return fig


def trust():
    fig, ax = new_slide("Dónde confiar y dónde no", f"6/{MAIN}")
    text(ax, 0.45, 5.95, "Acierto del rango exacto según el precio real", 15, fontweight="bold")
    recalls = [cv[f"recall_{k}"] for k in range(5)]
    bars(fig, 2.0, 2.4, 4.2, 3.1, ["Hasta 250k", "250–350k", "350–450k", "450–650k", "Más de 650k"], recalls,
         [WARN] + [DARK] * 4, lambda v: f"{es(v * 100)}%", 0.95)  # fmt: skip
    cards = [
        ("Se puede confiar", f"{es(cv['within1'] * 100)}% queda a un rango o menos. "
         "7 de cada 10 errores grandes de la prueba cayeron en revisión.", PALE, DARK),
        ("Con cuidado", "En los inmuebles más baratos acierta la mitad y siempre falla hacia arriba. "
         "En casas anteriores a 1970 acierta 52% frente a 66% en las demás.", "#FBEDE7", WARN),
        ("No se sabe", "Otras ciudades o tipos de inmueble (casi todo es Austin y casa unifamiliar) "
         "ni cómo envejece el modelo: los datos no traen fechas.", "#F1F3F2", MUTED),
    ]  # fmt: skip
    for i, (head, body, fill, edge) in enumerate(cards):
        y = 4.55 - i * 1.55
        box(ax, 6.95, y, 5.9, 1.4, fill, edge)
        text(ax, 7.15, y + 1.23, head, 14, fontweight="bold", color=edge)
        text(ax, 7.15, y + 0.86, body, 11.5, 62)
    takeaway(ax, "Úsese como apoyo al analista, no para fijar precios.", 0.45)
    return fig


def production():
    fig, ax = new_slide("En producción se vigila antes de conocer el precio", f"7/{MAIN}")
    text(ax, 0.45, 5.98, "Diseño semanal en AWS (propuesto, no desplegado; diagrama completo en el anexo A)", 14, color=MUTED)
    flow = [
        ("Lote semanal", "Archivo en S3"),
        ("Validar y preparar", "Esquema, unidades y variables"),
        ("Predecir", "SageMaker Batch Transform"),
        ("Decidir", "Regla de costo y muestra de auditoría"),
        ("Publicar", "Tabla en S3, consulta con Athena"),
    ]
    for i, (head, body) in enumerate(flow):
        x = 0.45 + i * 2.55
        card(ax, x, 4.25, 2.2, 1.35, head, body, head_size=13.5, body_size=11, wrap=22)
        if i < 4:
            arrow(ax, x + 2.23, 4.92, x + 2.52, 4.92)
    text(ax, 0.45, 3.9, "Alarma al puntuar, sin precio", 14, fontweight="bold", color=DARK)
    text(ax, 0.45, 3.55, "Se compara cada lote con la referencia (PSI). En la simulación, el lote que llegó en m² en vez "
         "de pies² fue el único que alertó.", 12.5, 46)  # fmt: skip
    text(ax, 0.45, 2.45, "Control cuando llega el precio", 14, fontweight="bold", color=DARK)
    text(ax, 0.45, 2.1, "Ese lote acertó 40% frente a 61–70% de los demás. Reentrenar no es automático: "
         "se compara con el modelo vigente y una persona aprueba.", 12.5, 46)  # fmt: skip
    picture(fig, "monitoring_simulation.png", 5.1, 1.5, 7.8, 2.55)
    takeaway(ax, "Siguiente: validar costos, correr un piloto en sombra y, si se cumple, activar la regla.", 0.45)
    return fig


def annex_architecture():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(0.25, H - 0.3, "Anexo A. Diseño completo: puntuación, precios reales y reentrenamiento", fontsize=15,
            fontweight="bold", color=DARK, va="center")  # fmt: skip
    picture(fig, "arquitectura_aws.png", 0.05, 0.05, W - 0.1, H - 0.65)
    return fig


def annex_tournament():
    fig, ax = new_slide("El torneo: 18 variantes con las mismas reglas", "Anexo B")
    t = pd.read_csv(ARTIFACTS / "tournament_summary.csv").sort_values("cost_per_1000")
    names = [
        v.replace("|none", "").replace("|svd", " + texto").replace("|tfidf", " + texto").replace("_", " ")
        for v in t["variante"]
    ]
    bars(fig, 3.4, 0.75, 8.8, 5.3, names, list(t["cost_per_1000"]), [DARK] + [LIGHT] * (len(t) - 1), es,
         t["cost_per_1000"].max() * 1.08, size=10.5)  # fmt: skip
    text(ax, 0.45, 0.4, "Costo por 1.000 inmuebles, validación cruzada. Menor es mejor. Las dos últimas son referencias sin modelo.",
         11, color=MUTED)  # fmt: skip
    return fig


def annex_segments():
    fig, ax = new_slide("No hay grupos claros: un solo modelo es suficiente", "Anexo C")
    picture(fig, "seg_sweep.png", 0.45, 2.6, W - 0.9, 3.5)
    text(ax, 0.45, 2.25, "Se agruparon los inmuebles con K-means usando variables estructurales, sin el precio. "
         "La silueta no pasa de 0,23: la población es más un continuo que dos o más grupos separados.\n"
         "Se comparó el modelo global contra variantes por grupo en las mismas particiones. Ninguna fue claramente mejor, "
         "así que se mantiene el global.", 14, 118)  # fmt: skip
    return fig


def annex_limits():
    fig, ax = new_slide("Lo que este trabajo todavía no demuestra", "Anexo D")
    table(ax, 0.45, 5.9, [4.4, 8.0], [
        ["Límite", "Cómo cerrarlo"],
        ["Los costos y la capacidad son supuestos", "Medirlos con negocio durante el piloto"],
        ["Se asume que la revisión acierta", "Auditar una muestra de revisiones contra el precio real"],
        ["La prueba no es independiente", "Evaluar con lotes nuevos en sombra"],
        ["Ventaja sobre revisar por baja confianza", "Comparar ambas reglas en el piloto"],
        ["No hay fechas en los datos", "Guardar fecha de publicación y de venta"],
        ["Casi todo es una ciudad y casas unifamiliares", "No extender sin datos de la nueva población"],
        ["La arquitectura no está desplegada", "Desplegar primero el flujo semanal y medir su costo"],
    ], height=0.6, size=13.5)  # fmt: skip
    return fig


def annex_app():
    fig, ax = new_slide("La aplicación: decidir y vigilar en la misma pantalla", "Anexo E")
    for x, name, head in [(0.45, "app_lote.png", "Lote: qué revisar primero"),
                          (6.85, "app_monitoreo.png", "Monitoreo: lote que llegó en m²")]:
        text(ax, x, 5.98, head, 14, fontweight="bold", color=DARK)
        picture(fig, name, x, 0.95, 6.0, 4.65, left=0.23)
    text(ax, 0.45, 0.72, "Datos sintéticos: muestran el funcionamiento, no el desempeño del modelo.", 11, color=MUTED)
    ax.text(0.45, 0.22, APP, fontsize=13, color=DARK, fontweight="bold", url=APP)
    return fig


SLIDES = [question, cost, solution, model, value, trust, production,
          annex_architecture, annex_tournament, annex_segments, annex_limits, annex_app]  # fmt: skip
if COVER.exists():
    SLIDES.insert(0, cover)

with PdfPages(REPORTS / "slides.pdf") as pdf:
    for build in SLIDES:
        figure = build()
        pdf.savefig(figure, dpi=220)
        plt.close(figure)
print("ok")
