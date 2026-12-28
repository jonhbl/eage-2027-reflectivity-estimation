"""Builds a PDF from a markdown file of this folder: display equations ($$ ... $$ on their own line) and inline ones ($ ... $)
are rendered by matplotlib mathtext, the markdown becomes HTML and Chrome (headless) prints it to PDF.

python guia/gerar_guia.py              guia_paper.md -> guia_paper.pdf
python guia/gerar_guia.py metodologia  metodologia.md -> metodologia.pdf"""

import base64
import io
import re
import subprocess
import sys
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image

FOLDER = Path(__file__).resolve().parent
NAME = sys.argv[1] if len(sys.argv) > 1 else "guia_paper"
SOURCE = FOLDER / f"{NAME}.md"
HTML = FOLDER / f"{NAME}.html"
PDF = FOLDER / f"{NAME}.pdf"
CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
CSS = """
@page { size: A4; margin: 17mm 16mm 17mm 16mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10.2pt; line-height: 1.45; color: #0b0b0b; }
h1 { font-size: 17pt; margin: 0 0 6pt 0; border-bottom: 2px solid #2a78d6; padding-bottom: 3pt; page-break-before: always; }
h1.first { page-break-before: avoid; }
h2 { font-size: 13pt; margin: 14pt 0 4pt 0; color: #0b0b0b; }
h3 { font-size: 11pt; margin: 10pt 0 3pt 0; color: #52514e; }
p { margin: 4pt 0; text-align: justify; }
ul, ol { margin: 3pt 0 3pt 0; padding-left: 18pt; }
li { margin: 1.5pt 0; }
table { border-collapse: collapse; margin: 6pt 0; width: 100%; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #c9c8c3; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #f4f3f0; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f4f3f0; padding: 0 2pt; }
.eq { text-align: center; margin: 6pt 0; page-break-inside: avoid; }
.eq img { max-width: 92%; }
img.figure { display: block; margin: 6pt auto; max-width: 100%; page-break-inside: avoid; }
blockquote { border-left: 3px solid #eda100; margin: 6pt 0; padding: 2pt 8pt; background: #fdf6e3; }
.cover { text-align: center; margin-top: 60pt; }
.cover h1 { border: none; font-size: 22pt; page-break-before: avoid; }
.cover p { text-align: center; }
"""


def equation(latex):
    """Display equation rendered by mathtext as an SVG image (data URI)."""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${latex}$", fontsize=12.5, color="#0b0b0b")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<div class="eq"><img src="data:image/svg+xml;base64,{encoded}"></div>'


def inline_equation(latex):
    """Inline equation as an SVG image aligned with the text baseline."""
    buffer = io.BytesIO()
    depth = math_to_image(f"${latex}$", buffer, prop=FontProperties(size=10.5), dpi=72, format="svg", color="#0b0b0b")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img style="vertical-align:-{depth:.2f}pt" src="data:image/svg+xml;base64,{encoded}">'


def build():
    text = SOURCE.read_text(encoding="utf-8")
    text = re.sub(r"^\$\$(.+?)\$\$\s*$", lambda m: "\n" + equation(m.group(1).strip()) + "\n", text, flags=re.M)
    text = re.sub(r"\$([^$\n]+)\$", lambda m: inline_equation(m.group(1)), text)
    body = markdown.markdown(text, extensions=["tables", "sane_lists", "md_in_html"])
    body = body.replace("<h1>", '<h1 class="first">', 1)
    body = re.sub(r'<img alt="([^"]*)" src="([^"]+)"', r'<img class="figure" alt="\1" src="\2"', body)
    HTML.write_text(f'<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>', encoding="utf-8")
    command = [str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header", "--allow-file-access-from-files", f"--print-to-pdf={PDF}", HTML.as_uri()]
    subprocess.run(command, check=True, capture_output=True, timeout=180)
    print("written", PDF)


if __name__ == "__main__":
    sys.exit(build())
