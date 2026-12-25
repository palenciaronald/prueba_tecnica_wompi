"""Build reports/slides.pdf (5 pages, one idea and one figure each) from reports/slides.md.

Run: uv run python scripts/build_slides.py
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"
text = (REPORTS / "slides.md").read_text(encoding="utf-8")
parts = [p.strip() for p in text.split("\n---\n")[1:]]
assert len(parts) == 5, len(parts)
with PdfPages(REPORTS / "slides.pdf") as pdf:
    for n, part in enumerate(parts, 1):
        lines = part.splitlines()
        title = lines[0].lstrip("# ").strip()
        figure = next(ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("figure:"))
        bullets = [ln[2:] for ln in lines[1:] if ln.startswith("- ")]
        fig = plt.figure(figsize=(13.33, 7.5))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.14, color="#1f3b5c"))
        ax.text(0.03, 0.93, "\n".join(textwrap.wrap(title, 62)), color="white", fontsize=22, fontweight="bold", va="center")
        y = 0.78
        for b in bullets:
            wrapped = textwrap.wrap(b, 36)
            ax.text(0.03, y, "•", fontsize=15, va="top")
            ax.text(0.05, y, "\n".join(wrapped), fontsize=15, va="top", linespacing=1.35)
            y -= 0.045 + 0.05 * len(wrapped)
        img = mpimg.imread(REPORTS / figure)
        h, w = img.shape[:2]
        box_w, box_h = 0.56, 0.74
        scale = min(box_w / w * 13.33, box_h / h * 7.5)
        fw, fh = w * scale / 13.33, h * scale / 7.5
        iax = fig.add_axes([0.42 + (box_w - fw) / 2, 0.06 + (box_h - fh) / 2, fw, fh])
        iax.imshow(img)
        iax.axis("off")
        ax.text(0.97, 0.02, f"{n}/5", ha="right", fontsize=10, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)
print("ok")
