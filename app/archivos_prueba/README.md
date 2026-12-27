# Archivos para probar la aplicación

Aplicación: <https://precioinmuebles.streamlit.app/>

**Son datos sintéticos.** Ninguna fila es un inmueble real y los precios son simulados: sirven para ver cómo funciona
la aplicación, no para medir el desempeño del modelo. Se generan con `scripts/make_demo_files.py`.

| Archivo | Dónde subirlo | Qué muestra |
|---|---|---|
| `1_lote_normal.csv` | Lote de inmuebles, o Monitoreo | Lista de trabajo; lote estable |
| `2_lote_con_falla_m2.csv` | Monitoreo | Alerta: el lote llega en m² en vez de pies² |
| `3_precios_simulados.csv` | Monitoreo, junto al lote normal | Desempeño cuando llegan los precios |
