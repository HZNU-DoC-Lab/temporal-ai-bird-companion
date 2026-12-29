"""Combine the author's Fig. 1a PNG with vector panels b–h at 183 mm wide."""
import base64
import os
from pathlib import Path

import fitz


def assemble(panel, build):
    panels = build / "panels"
    artwork = build / "artwork"
    artwork.mkdir(exist_ok=True, parents=True)
    points_per_mm = 72 / 25.4
    width = 183 * points_per_mm
    png = panel.read_bytes()
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Figure 1a must be a PNG export.")
    with fitz.open(panel) as src:
        height = width * src[0].rect.height / src[0].rect.width

    with fitz.open() as tile, fitz.open(panels / "Fig1_bh.pdf") as plots, fitz.open() as full:
        top = tile.new_page(width=width, height=height)
        top.insert_image(top.rect, stream=png)
        tile.save(panels / "Fig1a.pdf", garbage=4, deflate=True)
        total = height + plots[0].rect.height
        page = full.new_page(width=width, height=total)
        page.show_pdf_page(fitz.Rect(0, 0, width, height), tile, 0)
        page.show_pdf_page(fitz.Rect(0, height, width, total), plots, 0)
        full.save(artwork / "Fig1.pdf", garbage=4, deflate=True)
        page.get_pixmap(dpi=450).save(artwork / "Fig1.png")

    # Preserve editable text, paths and the original embedded illustration.
    svg = (panels / "Fig1_bh.svg").read_text(encoding="utf-8")
    body = svg[svg.index(">", svg.index("<svg ")) + 1:svg.rindex("</svg>")]
    encoded = base64.b64encode(png).decode("ascii")
    combined = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="183mm" height="{total/points_per_mm}mm" viewBox="0 0 {width} {total}">'
        f'<image id="Fig1a" x="0" y="0" width="{width}" height="{height}" '
        f'xlink:href="data:image/png;base64,{encoded}"/>'
        f'<g id="Fig1_bh" transform="translate(0 {height})">{body}</g></svg>'
    )
    (artwork / "Fig1.svg").write_text(combined, encoding="utf-8")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    assemble(
        Path(os.environ.get("TEMPORAL_PANEL", here / "panels" / "Fig1a.png")),
        Path(os.environ.get("TEMPORAL_OUTPUT", here / "build")),
    )
