"""
"With details" versions of finished photos: the item ID and the weights from
its QR tag set in a soft band along the bottom of the image (stays 1:1).

Used by the dashboard for single downloads and the "with details" ZIP.
"""

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Settings
BRAND_TEXT = "AURANA GOLD"     # small mark at the bottom right; "" to leave it out
# Tag fields shown, in this order, with the labels printed on your tags
FIELDS = [("GWT", "GWT"), ("NWT", "NWT"), ("SWT", "SWT"), ("SOL", "SOL"), ("CL", "CL"), ("DWT", "DWT")]
IVORY = (246, 239, 226)
GOLD = (222, 196, 140)
JPEG_QUALITY = 94


def parse_tag(full_qr: str | None) -> dict:
    """'LRG-1807/GWT-2.040/NWT-1.950/SWT-0.090//...' -> {'GWT': '2.040', ...}"""
    out = {}
    for seg in (full_qr or "").split("/"):
        m = re.fullmatch(r"([A-Z]{2,4})-([\d.]+)", seg.strip())
        if m and m.group(1) in {k for k, _ in FIELDS}:      # weights only, not the ID
            out[m.group(1)] = m.group(2)
    return out


def _font(name: str, size: int, axes: list[int] | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT_DIR / name), size)
    if axes:
        try:
            f.set_variation_by_axes(axes)
        except Exception:
            pass
    return f


def _band(w: int, h: int, top_frac: float) -> Image.Image:
    """Transparent-to-dark gradient over the bottom of the image."""
    band_h = int(h * top_frac)
    grad = Image.new("L", (1, band_h))
    for y in range(band_h):
        t = y / max(1, band_h - 1)
        grad.putpixel((0, y), int(205 * (t ** 1.6)))        # ease in: soft top edge
    grad = grad.resize((w, band_h))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dark = Image.new("RGBA", (w, band_h), (12, 11, 14, 255))
    dark.putalpha(grad)
    layer.paste(dark, (0, h - band_h))
    return layer


def render(photo: Path, name: str, full_qr: str | None = None) -> Image.Image:
    img = Image.open(photo).convert("RGB")
    w, h = img.size
    u = w / 1000                                             # layout unit (1000px wide = 1)
    weights = parse_tag(full_qr)
    shown = [(label, weights[k]) for k, label in FIELDS if k in weights]

    canvas = img.convert("RGBA")
    canvas.alpha_composite(_band(w, h, 0.30 if shown else 0.22))
    d = ImageDraw.Draw(canvas)

    pad_x, pad_b = int(44 * u), int(38 * u)
    # IDs in the tag-style mono: every character (the hyphen too) must read exactly
    # longer labels (a new product's category) are set smaller than a short tag ID
    id_size = 54 * max(34 / 54, min(1.0, 11 / max(1, len(name))))
    id_font = _font("IBMPlexMono-Medium.ttf", int(id_size * u))
    lbl_font = _font("IBMPlexMono-Regular.ttf", int(19 * u))
    val_font = _font("IBMPlexMono-Medium.ttf", int(27 * u))

    # weights row (bottom line)
    y_base = h - pad_b
    if shown:
        x = pad_x
        row_top = y_base - int(48 * u)
        for label, value in shown:
            d.text((x, row_top), label, font=lbl_font, fill=GOLD)
            d.text((x, row_top + int(20 * u)), value, font=val_font, fill=IVORY)
            col_w = max(d.textlength(label, font=lbl_font), d.textlength(value, font=val_font))
            x += int(col_w + 40 * u)
        id_bottom = row_top - int(26 * u)
    else:
        id_bottom = y_base

    # item ID above the weights, with a fine gold rule
    d.text((pad_x, id_bottom), name, font=id_font, fill=IVORY, anchor="ls")
    if shown:
        rule_y = id_bottom + int(15 * u)
        d.line([(pad_x, rule_y), (pad_x + int(64 * u), rule_y)], fill=GOLD, width=max(1, int(2 * u)))

    # brand mark, bottom right, letter-spaced
    if BRAND_TEXT:
        bf = _font("IBMPlexMono-Regular.ttf", int(16 * u))
        spaced = " ".join(BRAND_TEXT)
        tw = d.textlength(spaced, font=bf)
        d.text((w - pad_x - tw, y_base), spaced, font=bf, fill=GOLD + (230,), anchor="ls")
        dia = int(7 * u)
        cx, cy = int(w - pad_x - tw - 16 * u), int(y_base - 6 * u)
        d.polygon([(cx, cy - dia), (cx + dia, cy), (cx, cy + dia), (cx - dia, cy)], fill=GOLD)

    return canvas.convert("RGB")


def render_to(photo: Path, name: str, full_qr: str | None, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    render(photo, name, full_qr).save(dest, "JPEG", quality=JPEG_QUALITY)
    return dest
