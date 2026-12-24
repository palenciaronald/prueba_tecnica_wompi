# Validación de punta a punta
1. `uv sync`
2. Copiar el CSV a `data/raw/challenge_train.csv`.
3. `uv run python -m pricerange.cli train --data data/raw/challenge_train.csv`
4. Quitar `priceRange` de una muestra y correr `predict`; comprobar `uid,priceRange`.
5. `uv run pytest -q && uv run ruff check .`
6. `uv run streamlit run app/streamlit_app.py`; comparar con el paso 4.
7. `monitor` con un lote alterado; debe alertar.
