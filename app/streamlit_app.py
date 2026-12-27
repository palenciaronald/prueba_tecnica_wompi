"""Streamlit interface. Run: uv run streamlit run app/streamlit_app.py"""

import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pricerange.config import load_config
from pricerange.data import SchemaError
from pricerange.decision.cost import expected_accept_cost, review_flags_cost
from pricerange.monitoring.drift import _actual_props
from pricerange.monitoring.run import run_monitor
from pricerange.predict import load_artifact
from pricerange.ui import RECORD_DEFAULTS, known_categories, score_record, score_upload

DARK, LIGHT, PALE, INK, WARN, GREY = "#01845C", "#AAEBA9", "#EEFAEE", "#1C2B26", "#B4542D", "#A9B5B0"
CLASSES = load_config("data")["class_order"]
LABELS = ["Hasta 250k", "250–350k", "350–450k", "450–650k", "Más de 650k"]
NAMES = dict(zip(CLASSES, LABELS, strict=True))
VARIABLES = {
    "lotSizeSqFt": "Tamaño del lote (pies²)", "yearBuilt": "Año de construcción", "numOfBedrooms": "Habitaciones",
    "numOfBathrooms": "Baños", "avgSchoolRating": "Calificación escolar", "garageSpaces": "Garajes",
    "MedianStudentsPerTeacher": "Estudiantes por docente", "numOfPatioAndPorchFeatures": "Patio y porche",
    "latitude": "Latitud", "longitude": "Longitud", "homeType": "Tipo de inmueble", "city": "Ciudad", "hasSpa": "Tiene spa",
}
PROBS = [f"p_{k}" for k in range(len(CLASSES))]
BIZ = load_config("business")
SAMPLE_DIR = Path(__file__).parent / "archivos_prueba"
SAMPLES = [("1_lote_normal.csv", "Lote normal"), ("2_lote_con_falla_m2.csv", "Lote con falla (m²)"),
           ("3_precios_simulados.csv", "Precios simulados")]

st.set_page_config(page_title="Rango de precio", layout="wide")
st.markdown(f"""<style>
.hero {{background:{DARK}; border-bottom:6px solid {LIGHT}; border-radius:14px; padding:22px 28px; margin-bottom:14px;}}
.hero h1 {{color:white; margin:0; padding:0; font-size:1.9rem;}}
.hero p {{color:{LIGHT}; margin:6px 0 0 0;}}
[data-testid="stMetric"] {{background:{PALE}; border:1px solid {LIGHT}; border-radius:12px; padding:14px 16px;}}
[data-testid="stMetricValue"] {{color:{DARK};}}
.verdict {{border-radius:14px; padding:18px 22px; margin:6px 0 14px 0;}}
.verdict h2 {{margin:0; padding:0; font-size:1.5rem;}}
.verdict p {{margin:6px 0 0 0;}}
.ok {{background:{PALE}; border:2px solid {DARK};}}
.review {{background:#FBEDE7; border:2px solid {WARN};}}
</style>""", unsafe_allow_html=True)

_, meta = load_artifact()
st.markdown('<div class="hero"><h1>Rango de precio de inmuebles</h1>'
            '<p>El modelo estima; la regla de negocio decide qué revisar.</p></div>', unsafe_allow_html=True)


def verdict(review: bool, title: str, detail: str) -> None:
    st.markdown(f'<div class="verdict {"review" if review else "ok"}"><h2>{title}</h2><p>{detail}</p></div>',
                unsafe_allow_html=True)


def bars(data: pd.DataFrame, value: str, fmt: str, highlight: str) -> alt.LayerChart:
    base = alt.Chart(data).encode(x=alt.X("rango:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y(f"{value}:Q", title=None, axis=None), tooltip=["rango", alt.Tooltip(value, format=fmt)])
    marks = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition(highlight, alt.value(DARK), alt.value(LIGHT)))
    text = base.mark_text(dy=-9, color=INK).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return (marks + text).properties(height=280).configure_view(strokeWidth=0)


def histogram(lot: pd.DataFrame, column: str) -> alt.Chart:
    """Distribution of one input variable of the lot."""
    values = lot[[column]].dropna()
    if column == "lotSizeSqFt":  # a few huge lots would flatten the chart
        values = values[values[column] <= values[column].quantile(0.95)]
    if values[column].dtype.kind in "if":
        x = alt.X(f"{column}:Q", bin=alt.Bin(maxbins=20), title=None)
    else:
        x = alt.X(f"{column}:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0, labelLimit=90))
    chart = alt.Chart(values).mark_bar(color=DARK, cornerRadiusEnd=3).encode(
        x=x, y=alt.Y("count():Q", title=None), tooltip=[alt.Tooltip("count():Q", title="inmuebles")])
    return chart.properties(height=200, title=VARIABLES[column])


def against_training(lot: pd.DataFrame, column: str) -> alt.Chart:
    """Share of the lot and of the training data in each bin or category of one variable."""
    ref = meta["reference_distributions"]["features"][column]
    if ref["type"] == "numeric":
        edges = ref["edges"]
        digits = 3 if column in ("latitude", "longitude") else 0 if max(edges) > 100 else 1
        groups = [f"{lo:,.{digits}f} – {hi:,.{digits}f}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    else:
        groups = [*ref["levels"], "otros"]
    data = pd.concat([pd.DataFrame({"tramo": groups, "origen": name, "parte": parts})
                      for name, parts in (("Entrenamiento", ref["props"]), ("Lote", _actual_props(lot[column], ref)))])
    return alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("tramo:N", sort=groups, title=None, axis=alt.Axis(labelAngle=-30, labelLimit=120)),
        xOffset=alt.XOffset("origen:N", sort=["Entrenamiento", "Lote"]),
        y=alt.Y("parte:Q", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("origen:N", title=None, sort=["Entrenamiento", "Lote"], legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Entrenamiento", "Lote"], range=[GREY, DARK])),
        tooltip=["tramo", "origen", alt.Tooltip("parte", format=".0%")],
    ).properties(height=300)


with st.sidebar:
    st.subheader("Reglas de negocio")
    st.caption("Son supuestos. Muévelos para ver cómo cambia la decisión; el modelo no se vuelve a entrenar.")
    capacity = st.slider("Capacidad de revisión", 0, 100, int(BIZ["review_capacity"] * 100), 5, format="%d%%") / 100
    review_cost = st.slider("Costo de revisar (1 = base)", 0.5, 3.0, float(BIZ["review_cost"]), 0.25)
    st.divider()
    st.markdown("**Archivos de prueba** (sintéticos)")
    for name, label in SAMPLES:
        st.download_button(f"⬇️ {label}", (SAMPLE_DIR / name).read_bytes(), name, "text/csv", width="stretch")
    st.divider()
    st.caption(f"Errores: un rango cuesta {BIZ['error_cost_by_distance'][1]:g}; dos o más, {BIZ['error_cost_by_distance'][2]:g}.")
    st.caption(f"Modelo {meta['variant'].split('|')[0].replace('_', ' ')} · versión {meta['version']}")
cfg = {**BIZ, "review_cost": review_cost, "review_capacity": capacity}

tab_file, tab_one, tab_mon = st.tabs(["📄 Lote de inmuebles", "🏠 Un inmueble", "📈 Monitoreo"])

with tab_file:
    up = st.file_uploader("CSV con el esquema de entrenamiento, sin priceRange", type="csv")
    if up is None:
        st.info("Sube un lote para ver qué revisar primero.")
    else:
        try:
            out = score_upload(up)
        except SchemaError as exc:
            st.error(f"Entrada inválida: {exc}")
        else:
            proba = out[PROBS].to_numpy()
            flags = review_flags_cost(proba, cfg)
            exp = expected_accept_cost(proba, cfg=cfg)
            none = exp.sum()
            rule = none + (review_cost - exp[flags]).sum()
            share = flags.mean() if len(out) else 0.0
            at_random = share * review_cost * len(out) + (1 - share) * none
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Inmuebles", len(out))
            c2.metric("A revisión", int(flags.sum()), f"{share:.0%} del lote", delta_color="off")
            c3.metric("Salen directo", int((~flags).sum()))
            c4.metric("Menos costo que al azar", f"{1 - rule / at_random:.0%}" if at_random > 0 else "-",
                      help="Costo esperado según las probabilidades, revisando la misma cantidad. No usa precios reales.")

            view = out.assign(needs_review=flags, expected_cost=exp.round(2), rango=out.priceRange.map(NAMES),
                              decision=np.where(flags, "Revisar", "Aceptar"))
            left, right = st.columns(2)
            with left:
                st.markdown("**Rangos estimados en el lote**")
                counts = view.rango.value_counts().reindex(LABELS, fill_value=0).rename_axis("rango").reset_index(name="inmuebles")
                st.altair_chart(bars(counts, "inmuebles", "d", "true"), width="stretch")
            with right:
                st.markdown("**Confianza y costo de equivocarse**")
                dots = alt.Chart(view).mark_circle(size=60, opacity=0.7).encode(
                    x=alt.X("confidence:Q", title="confianza", axis=alt.Axis(format="%")),
                    y=alt.Y("expected_cost:Q", title="costo esperado"),
                    color=alt.Color("decision:N", title=None, scale=alt.Scale(domain=["Revisar", "Aceptar"], range=[WARN, DARK])),
                    tooltip=["uid", "rango", alt.Tooltip("confidence", format=".0%"), "expected_cost", "decision"],
                )
                st.altair_chart(dots.properties(height=280).interactive(), width="stretch")

            with st.expander("📊 Cómo es este lote", expanded=True):
                up.seek(0)
                lot = pd.read_csv(up)
                shown = ("lotSizeSqFt", "yearBuilt", "numOfBedrooms", "numOfBathrooms", "avgSchoolRating", "homeType")
                for start in range(0, len(shown), 3):
                    for col, name in zip(st.columns(3), shown[start:start + 3], strict=True):
                        col.altair_chart(histogram(lot, name), width="stretch")

            st.markdown("**Lista de trabajo** (primero lo que más conviene revisar)")
            only = st.toggle("Ver solo los que van a revisión", value=False)
            table = view[view.needs_review] if only else view
            st.dataframe(
                table.sort_values("expected_cost", ascending=False)[["uid", "rango", "confidence", "expected_cost", "decision"]],
                width="stretch", hide_index=True,
                column_config={
                    "rango": "Rango estimado",
                    "confidence": st.column_config.ProgressColumn("Confianza", min_value=0.0, max_value=1.0, format="percent"),
                    "expected_cost": st.column_config.NumberColumn("Costo esperado", format="%.2f"),
                    "decision": "Decisión",
                },
            )
            result = view.drop(columns=["rango", "decision"])
            st.download_button("⬇️ Descargar predicciones", result.to_csv(index=False), "predicciones.csv", "text/csv",
                               type="primary")

with tab_one:
    rec = dict(RECORD_DEFAULTS)
    cats = known_categories()
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Ubicación y tipo**")
        rec["city"] = st.selectbox("Ciudad", cats["city"],
                                   index=cats["city"].index(rec["city"]) if rec["city"] in cats["city"] else 0)
        rec["homeType"] = st.selectbox("Tipo de inmueble", cats["homeType"],
                                       index=cats["homeType"].index(rec["homeType"]) if rec["homeType"] in cats["homeType"] else 0)
        rec["latitude"] = st.number_input("Latitud", value=rec["latitude"], format="%.5f")
        rec["longitude"] = st.number_input("Longitud", value=rec["longitude"], format="%.5f")
    with b:
        st.markdown("**La vivienda**")
        rec["yearBuilt"] = st.slider("Año de construcción", 1900, 2026, rec["yearBuilt"])
        rec["lotSizeSqFt"] = st.number_input("Lote (pies²)", value=rec["lotSizeSqFt"], step=500.0)
        rec["numOfBedrooms"] = st.slider("Habitaciones", 0, 10, rec["numOfBedrooms"])
        rec["numOfBathrooms"] = st.slider("Baños", 0.0, 10.0, rec["numOfBathrooms"], 0.5)
    with c:
        st.markdown("**Extras y entorno**")
        rec["garageSpaces"] = st.slider("Garajes", 0, 6, rec["garageSpaces"])
        rec["numOfPatioAndPorchFeatures"] = st.slider("Patio y porche", 0, 8, rec["numOfPatioAndPorchFeatures"])
        rec["avgSchoolRating"] = st.slider("Calificación escolar", 0.0, 10.0, rec["avgSchoolRating"], 0.1)
        rec["MedianStudentsPerTeacher"] = st.slider("Estudiantes por docente", 5, 30, rec["MedianStudentsPerTeacher"])
        rec["hasSpa"] = st.toggle("Tiene spa", rec["hasSpa"])
    rec["description"] = st.text_area("Descripción del anuncio (en inglés)", rec["description"])

    row = score_record(rec).iloc[0]
    proba = row[PROBS].to_numpy(dtype=float)[None, :]
    cost = float(expected_accept_cost(proba, cfg=cfg)[0])
    review = cost > review_cost and capacity > 0
    verdict(review, f"{'🔎 Revisar' if review else '✅ Aceptar'} · rango estimado {NAMES[row.priceRange]}",
            f"Confianza {row.confidence:.0%}. Aceptar la estimación cuesta {cost:.2f} en promedio y revisar cuesta {review_cost:g}.")
    dist = pd.DataFrame({"rango": LABELS, "probabilidad": proba[0]})
    st.altair_chart(bars(dist, "probabilidad", ".0%", f"datum.rango == '{NAMES[row.priceRange]}'"), width="stretch")
    st.caption("En un lote, además, solo entran a revisión los de mayor costo hasta llenar la capacidad.")

with tab_mon:
    st.write("Sube el lote que llegó. Los precios reales se agregan cuando existan.")
    left, right = st.columns(2)
    batch = left.file_uploader("Lote (CSV de entrada)", type="csv", key="i")
    prices = right.file_uploader("Precios reales (opcional: uid, priceRange, sale_date)", type="csv", key="r")
    if batch is not None:
        try:
            scored = score_upload(batch)
            with tempfile.TemporaryDirectory() as tmp:
                paths = {"p": Path(tmp) / "p.csv", "i": Path(tmp) / "i.csv"}
                scored.to_csv(paths["p"], index=False)
                paths["i"].write_bytes(batch.getvalue())
                if prices is not None:
                    paths["r"] = Path(tmp) / "r.csv"
                    paths["r"].write_bytes(prices.getvalue())
                rep = run_monitor(paths["p"], paths.get("r"), paths["i"], output_dir=Path(tmp) / "out")
        except (SchemaError, KeyError, ValueError) as exc:
            st.error(f"No se pudo monitorear: {exc}")
        else:
            icons = {"ok": "🟢 estable", "warn": "🟡 aviso", "alert": "🔴 alerta", "insufficient": "⚪ pocos datos"}
            bad = bool(rep["alerts"])
            verdict(bad, "🚨 El lote tiene alertas" if bad else "✅ Lote estable",
                    " ".join(rep["actions"]) or "No se requiere ninguna acción.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Inmuebles", rep["n"])
            c2.metric("PSI de las predicciones", f"{rep['prediction_psi']['value']:.3f}")
            c3.metric("Alertas", len(rep["alerts"]))
            drift = pd.DataFrame([
                {"Variable": k, "CSI": v["value"], "Estado CSI": icons[v["status"]],
                 "Jensen-Shannon": rep["js"][k]["value"], "Umbral JS": rep["js"][k]["threshold"],
                 "Sobre el ruido": "Sí" if rep["js"][k]["status"] != "ok" else "No"}
                for k, v in rep.get("csi", {}).items() if k in rep["js"]
            ]).sort_values("CSI", ascending=False)
            st.dataframe(drift, width="stretch", hide_index=True, column_config={
                k: st.column_config.NumberColumn(format="%.3f") for k in ("CSI", "Jensen-Shannon", "Umbral JS")})
            st.markdown("**El lote frente al entrenamiento**")
            batch.seek(0)
            lot = pd.read_csv(batch)
            worst = drift.Variable.iloc[0]
            options = list(VARIABLES)
            picked = st.selectbox("Variable (aparece primero la que más cambió)", options, index=options.index(worst),
                                  format_func=VARIABLES.get, key=f"var_{batch.file_id}")
            st.altair_chart(against_training(lot, picked), width="stretch")
            for perf in rep.get("performance", []):
                st.markdown(f"**Desempeño con precios reales** · {icons.get(perf['status'], perf['status'])}")
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Precios cruzados", perf["n_matched"])
                p2.metric("Acierto", f"{perf['accuracy']:.0%}")
                p3.metric("A un rango o menos", f"{perf['within1']:.0%}")
                p4.metric("Costo por 1.000", f"{perf['cost_per_1000']:.0f}")
    else:
        st.info("Sube un lote para compararlo con los datos de entrenamiento.")
