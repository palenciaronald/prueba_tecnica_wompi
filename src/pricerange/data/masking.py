"""Mask price amounts written in listing descriptions (target leakage)."""

from __future__ import annotations

import re

import pandas as pd

TOKEN = " PRICEAMT "

# Amounts without "$" followed by an area unit are sizes, not prices.
_NOT_AREA = r"(?!\s?(?:sq|sf\b|s\.f|square|ft\b|feet|acre))"

_PATTERNS = [
    # $450,000 / $ 1.2M / $450k / $1,200,000.00
    re.compile(r"\$\s?\d[\d,\.]*\s?(?:[kKmM]\b|million\b|mil\b)?", re.I),
    # 450k / 1.2m / 450K
    re.compile(r"\b\d[\d,\.]*\s?(?:k|m|million)\b(?=[^a-z]|$)" + _NOT_AREA, re.I),
    # bare amounts with thousands separators: 450,000
    re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b" + _NOT_AREA, re.I),
    # 6-digit or longer plain numbers (e.g. 450000)
    re.compile(r"\b\d{6,}\b" + _NOT_AREA, re.I),
]


def mask_text(text: str | None) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    out = str(text)
    for pat in _PATTERNS:
        out = pat.sub(TOKEN, out)
    return re.sub(r"\s+", " ", out).strip()


def mask_prices(series: pd.Series) -> pd.Series:
    """Return the series with price amounts replaced by a neutral token; nulls become ''."""
    return series.map(mask_text)
