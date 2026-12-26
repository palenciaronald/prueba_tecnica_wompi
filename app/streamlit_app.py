"""Streamlit interface. Run: uv run streamlit run app/streamlit_app.py"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from pricerange.config import load_config
from pricerange.data import SchemaError
from pricerange.monitoring.run import run_monitor
from pricerange.predict import load_artifact
from pricerange.ui import RECORD_DEFAULTS, known_categories, score_record, score_upload

st.set_page_config(page_title="Rango de precio", layout="wide")
st.title("Estimación del rango de precio de inmuebles")
_, meta = load_artifact()
st.caption(f"Modelo {meta['variant'].split('|')[0]} versión {meta['version']}. Probabilidades calibradas; los costos de la regla de revisión son supuestos (config/business.yaml).")
cats = known_categories()

tab_file, tab_one, tab_mon = st.tabs(["Archivo CSV", "Un registro", "Monitoreo"])

with tab_file:
    up = st.file_uploader("CSV con el esquema de entrenamiento, sin priceRange", type="csv")
    if up is not None:
        try:
            out = score_upload(up)
        except SchemaError as exc:
            st.error(f"Entrada inválida: {exc}")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Inmuebles", len(out))
            c2.metric("En revisión detallada", int(out.needs_review.sum()))
            c3.metric("Costo esperado medio de aceptar", f"{out.expected_cost.mean():.2f}" if len(out) else "-")
            st.dataframe(out, use_container_width=True)
            st.download_button("Descargar predicciones", out.to_csv(index=False), "predicciones.csv", "text/csv")

with tab_one:
    with st.expander("Datos del inmueble", expanded=True):
        rec = dict(RECORD_DEFAULTS)
        a, b = st.columns(2)
        rec["uid"] = a.number_input("uid", value=1, step=1)
        rec["city"] = a.selectbox("Ciudad", cats["city"], index=cats["city"].index(rec["city"]) if rec["city"] in cats["city"] else 0)
        rec["homeType"] = a.selectbox("Tipo de inmueble", cats["homeType"], index=cats["homeType"].index(rec["homeType"]) if rec["homeType"] in cats["homeType"] else 0)
        rec["latitude"] = a.number_input("Latitud", value=rec["latitude"], format="%.5f")
        rec["longitude"] = a.number_input("Longitud", value=rec["longitude"], format="%.5f")
        rec["yearBuilt"] = a.number_input("Año de construcción", value=rec["yearBuilt"], step=1)
        rec["lotSizeSqFt"] = b.number_input("Lote (pies²)", value=rec["lotSizeSqFt"])
        rec["numOfBedrooms"] = b.number_input("Habitaciones", value=rec["numOfBedrooms"], step=1)
        rec["numOfBathrooms"] = b.number_input("Baños", value=rec["numOfBathrooms"])
        rec["garageSpaces"] = b.number_input("Garajes", value=rec["garageSpaces"], step=1)
        rec["numOfPatioAndPorchFeatures"] = b.number_input("Patio y porche", value=rec["numOfPatioAndPorchFeatures"], step=1)
        rec["avgSchoolRating"] = b.number_input("Calificación escolar", value=rec["avgSchoolRating"])
        rec["MedianStudentsPerTeacher"] = b.number_input("Estudiantes por docente", value=rec["MedianStudentsPerTeacher"], step=1)
        rec["hasSpa"] = b.checkbox("Tiene spa", rec["hasSpa"])
        rec["description"] = st.text_area("Descripción del anuncio", rec["description"])
    if st.button("Estimar"):
        row = score_record(rec).iloc[0]
        st.subheader(f"Rango estimado: {row.priceRange}")
        st.write(f"Confianza {row.confidence:.2f} | Costo esperado de aceptar la estimación {row.expected_cost:.2f} | "
                 f"Revisión detallada: {'sí' if row.needs_review else 'no'}")
        st.caption("En un solo registro la revisión depende de la capacidad del lote: con un inmueble se revisa si el costo esperado supera el de revisar.")
        classes = load_config("data")["class_order"]
        st.bar_chart(pd.Series([row[f"p_{k}"] for k in range(5)], index=classes))

with tab_mon:
    st.write("Sube las predicciones de un lote y, opcionalmente, el CSV de entrada y los precios reales.")
    p = st.file_uploader("Predicciones (salida del comando predict)", type="csv", key="p")
    i = st.file_uploader("CSV de entrada del lote (para CSI)", type="csv", key="i")
    r = st.file_uploader("Precios reales (uid, priceRange)", type="csv", key="r")
    if p is not None and st.button("Calcular"):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for k, f in (("p", p), ("i", i), ("r", r)):
                if f is not None:
                    paths[k] = Path(tmp) / f"{k}.csv"
                    paths[k].write_bytes(f.getvalue())
            rep = run_monitor(paths["p"], paths.get("r"), paths.get("i"), output_dir=Path(tmp) / "out")
        st.write("Alertas:", rep["alerts"] or "ninguna")
        st.code(json.dumps({k: v for k, v in rep.items() if k != "report_path"}, indent=2))
