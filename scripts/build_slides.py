"""Build reports/slides.pdf (5 pages) from reports/slides.md. Run: uv run python scripts/build_slides.py"""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

text = open("reports/slides.md", encoding="utf-8").read()
parts = [p.strip() for p in text.split("\n---\n")[1:]]
assert len(parts) == 5, len(parts)
with PdfPages("reports/slides.pdf") as pdf:
    for part in parts:
        lines = part.splitlines()
        title = lines[0].lstrip("# ").strip()
        bullets = [ln[2:] for ln in lines[1:] if ln.startswith("- ")]
        fig = plt.figure(figsize=(13.33, 7.5))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0.88), 1, 0.12, color="#1f3b5c"))
        ax.text(0.04, 0.93, title, color="white", fontsize=28, fontweight="bold", va="center")
        y = 0.78
        for b in bullets:
            wrapped = textwrap.wrap(b, 85)
            ax.text(0.05, y, "•", fontsize=20, va="top")
            ax.text(0.08, y, "\n".join(wrapped), fontsize=20, va="top", linespacing=1.4)
            y -= 0.07 + 0.065 * len(wrapped)
        pdf.savefig(fig)
        plt.close(fig)
print("ok")
