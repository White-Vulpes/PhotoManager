"""
Catalogue PDFs: several designs on each A4 page, each with its number, ID and
tag weights underneath. Used by the dashboard's Catalogue tab.

Photos are embedded as they are (JPEG), scaled down only when a page holds many
small designs, so the file stays light enough to send on WhatsApp.
"""

import io
from datetime import datetime
from pathlib import Path

from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Settings
BRAND_TEXT = "AURANA GOLD"
LAYOUTS = {1: (1, 1), 2: (1, 2), 4: (2, 2), 6: (2, 3), 9: (3, 3), 12: (3, 4)}   # per page: (cols, rows)
FIELDS = ["GWT", "NWT", "SWT", "SOL", "CL"]
PRINT_DPI = 190                     # photos are scaled to about this for their printed size
GOLD = (0.56, 0.43, 0.20)
INK = (0.09, 0.09, 0.11)
MUTED = (0.45, 0.45, 0.48)
RULE = (0.86, 0.80, 0.69)

_fonts_ready = False


def _fonts():
    global _fonts_ready
    if _fonts_ready:
        return
    pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "IBMPlexMono-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("MonoMed", str(FONT_DIR / "IBMPlexMono-Medium.ttf")))
    pdfmetrics.registerFont(TTFont("Serif", str(FONT_DIR / "BodoniModa-Italic.ttf")))
    _fonts_ready = True


def _image(path: Path, side_pt: float) -> ImageReader:
    """The photo at about PRINT_DPI for its printed size (never upscaled)."""
    want = int(side_pt / 72 * PRINT_DPI)
    with Image.open(path) as im:
        if max(im.size) <= want * 1.15:
            return ImageReader(str(path))
        im = im.convert("RGB")
        im.thumbnail((want, want), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88, optimize=True)
    buf.seek(0)
    return ImageReader(buf)


def _weights_lines(c, parts, width, size):
    """Lay the weights out on one line, shrinking the type a little if needed,
    else on two lines. Returns (size, [[(label, value), ...], ...])."""
    def w(ps, s):
        return sum(pdfmetrics.stringWidth(l, "Mono", s * .78) + s * .35 +
                   pdfmetrics.stringWidth(v, "MonoMed", s) for l, v in ps) + s * 1.1 * (len(ps) - 1)
    s = size
    while s > max(6, size * .86) and w(parts, s) > width:     # shrink a little at most
        s -= .25
    if w(parts, s) <= width:
        return s, [parts]
    half = (len(parts) + 1) // 2
    s = size
    while s > 5.5 and max(w(parts[:half], s), w(parts[half:], s)) > width:
        s -= .25
    return s, [parts[:half], parts[half:]]


def _draw_weights(c, x, y, line, s):
    for label, value in line:
        c.setFillColorRGB(*GOLD)
        c.setFont("Mono", s * .78)
        c.drawString(x, y, label)
        x += pdfmetrics.stringWidth(label, "Mono", s * .78) + s * .35
        c.setFillColorRGB(*INK)
        c.setFont("MonoMed", s)
        c.drawString(x, y, value)
        x += pdfmetrics.stringWidth(value, "MonoMed", s) + s * 1.1


def build(items: list[dict], per_page: int = 4, title: str = "", show_ids: bool = True,
          show_weights: bool = True, numbered: bool = True) -> bytes:
    """items: [{"path": Path, "label": str | None, "weights": {"GWT": "2.040", ...}}]"""
    _fonts()
    cols, rows = LAYOUTS.get(per_page, LAYOUTS[4])
    per_page = cols * rows
    W, H = A4
    M = 36                                     # page margin
    top, bottom = H - M - 40, M + 16           # content area below the header, above the footer
    gap = 22 if per_page <= 2 else 16 if per_page <= 6 else 12
    cell_w = (W - 2 * M - gap * (cols - 1)) / cols
    cell_h = (top - bottom - gap * (rows - 1)) / rows
    k = max(.75, min(1.35, cell_w / 250))      # type scale for the cell size
    id_size, w_size, n_size = 12.5 * k, 9 * k, 7.6 * k
    has_line1 = numbered or show_ids
    text_h = (id_size * 1.5 if has_line1 else 0) + (w_size * 2.9 if show_weights else 0) + 6 * k
    side = min(cell_w, cell_h - text_h)
    # rows only as tall as their content, the grid centred in the space left
    row_h = side + text_h
    gap_v = min(gap * 1.8, (top - bottom - rows * row_h) / max(1, rows - 1)) if rows > 1 else 0
    top -= max(0, (top - bottom - rows * row_h - (rows - 1) * gap_v) / 2)

    pages = max(1, -(-len(items) // per_page))
    title = (title or "").strip() or "Collection"
    stamp = datetime.now().strftime("%d %b %Y")
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle(f"{BRAND_TEXT.title()} · {title}")
    c.setAuthor(BRAND_TEXT.title())

    for p in range(pages):
        c.setFillColorRGB(1, 1, 1)
        c.rect(0, 0, W, H, stroke=0, fill=1)
        # header: brand, title, date, a fine gold rule
        c.setFillColorRGB(*GOLD)
        c.setFont("MonoMed", 8)
        c.drawString(M, H - M - 10, BRAND_TEXT, charSpace=2.6)
        c.setFillColorRGB(*INK)
        c.setFont("Serif", 17)
        c.drawRightString(W - M, H - M - 12, title)
        c.setFillColorRGB(*MUTED)
        c.setFont("Mono", 7)
        c.drawString(M, H - M - 22, stamp)
        c.setStrokeColorRGB(*RULE)
        c.setLineWidth(.6)
        c.line(M, H - M - 28, W - M, H - M - 28)
        # footer
        c.setFont("Mono", 7)
        c.setFillColorRGB(*MUTED)
        c.drawCentredString(W / 2, M - 4, f"{p + 1} / {pages}")

        for i, it in enumerate(items[p * per_page:(p + 1) * per_page]):
            col, row = i % cols, i // cols
            x0 = M + col * (cell_w + gap)
            y_top = top - row * (row_h + gap_v)
            ix = x0 + (cell_w - side) / 2
            iy = y_top - side
            # photo with softly rounded corners
            c.saveState()
            path = c.beginPath()
            path.roundRect(ix, iy, side, side, 5 * k)
            c.clipPath(path, stroke=0, fill=0)
            c.drawImage(_image(Path(it["path"]), side), ix, iy, side, side)
            c.restoreState()

            y = iy - id_size * 1.25
            if has_line1:
                x = ix
                if numbered:
                    num = f"{p * per_page + i + 1:02d}"
                    c.setFillColorRGB(*GOLD)
                    c.setFont("Mono", n_size)
                    c.drawString(x, y, num)
                    x += pdfmetrics.stringWidth(num, "Mono", n_size) + n_size * 1.2
                if show_ids and it.get("label"):
                    label, size = it["label"], id_size
                    while size > 6 and pdfmetrics.stringWidth(label, "MonoMed", size) > ix + side - x:
                        size -= .25
                    c.setFillColorRGB(*INK)
                    c.setFont("MonoMed", size)
                    c.drawString(x, y, label)
                y -= w_size * 1.55
            if show_weights:
                parts = [(f, it["weights"][f]) for f in FIELDS if (it.get("weights") or {}).get(f)]
                if parts:
                    s, lines = _weights_lines(c, parts, side, w_size)
                    for line in lines:
                        _draw_weights(c, ix, y, line, s)
                        y -= s * 1.45
        c.showPage()
    c.save()
    return buf.getvalue()
