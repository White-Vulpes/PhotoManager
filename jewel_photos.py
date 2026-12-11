"""
Jewellery photo finisher.

1. Reads every photo in  input/
2. Finds the QR code in the photo and reads its ID
3. Sends the photo to Gemini Nano Banana 2.1 for a finished product shot
   (the QR tag is removed from the picture)
4. Saves the result as  output/<QR_ID>.jpg
5. Moves the original to  input/done/<QR_ID>.<ext>

Only one image per QR ID: if output/<QR_ID>.jpg already exists, later photos
with the same QR go to input/duplicates/ and use no credits.
Photos where no QR is found are still generated: the AI image goes to
output/no_qr/<original name>.jpg and the original to input/no_qr/, so you can
rename it to the QR ID yourself.

Usage:
    python jewel_photos.py            # process what's in input/ once
    python jewel_photos.py --watch    # keep running, pick up new photos as you add them
    python jewel_photos.py --dry-run  # only read QR codes, no AI calls, nothing moved
    python jewel_photos.py --prepare-only  # preview the zoomed 1:1 squares the AI gets (free)
    python jewel_photos.py --redo                 # regenerate every item in input/done
    python jewel_photos.py --redo LRG-1807        # regenerate just one item
    python jewel_photos.py --redo --style dark_velvet   # try another look
Styles: ivory_marble (default), dark_velvet, silk_blush, white_studio
"""

import argparse
import base64
import csv
import io
import os
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageCms, ImageOps

# ----------------------------------------------------------------------------
# Settings (edit these)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
LOG_FILE = BASE_DIR / "log.csv"

MODEL = "gemini-nano-banana-2.1"
ASPECT_RATIO = "1:1"      # square works best for Odoo product pages
IMAGE_SIZE = "1K"         # "1K" is cheapest; "2K" / "4K" cost more
THINKING_LEVEL = "medium"   # "minimal" | "medium" | "high"; medium follows the
                            # "don't change the piece" rules much better
# Pre-processing: every photo becomes a 1:1 square zoomed in on the jewellery
CROP_TO_JEWELLERY = True  # zoom in on the piece so the AI sees full detail
ZOOM_MARGIN = 1.3         # space around the piece: 1.15 = very tight, 1.5 = loose
MIN_UPLOAD_PX = 1024      # small crops are enlarged to at least this
MAX_UPLOAD_PX = 2048      # and shrunk to at most this
SAVE_PREPARED = True      # keep a copy of what the AI receives in prepared/
AI_FRAMING = False        # True: Gemini finds the piece before framing and cuts bracelets out on their own.
                          # Off: it could clip parts of bracelets. The colour method frames every photo.
LOW_RES_PX = 2000         # photos smaller than this (long side) are flagged: usually a WhatsApp copy
PREPARED_DIR = BASE_DIR / "prepared"
JPEG_QUALITY = 95
WATCH_INTERVAL_SEC = 5

# Pick the look for your whole catalogue (keep one style so the shop looks consistent).
STYLE = "silk_blush"  # ivory_marble | dark_velvet | silk_blush | white_studio

STYLES = {
    # Warm, bright luxury look - suits gold and diamonds, works on any shop theme
    "ivory_marble": """\
SCENE: The piece rests on a polished ivory-white marble surface with very faint
grey veining and a soft, subtle mirror reflection of the piece beneath it.
The background is a smooth, softly out-of-focus gradient from warm champagne to
pale blush, with a few gentle, creamy bokeh highlights far behind the piece.
Elegant, airy, high-end boutique feel.""",

    # Rich, dramatic look - makes gold glow and stones pop
    "dark_velvet": """\
SCENE: The piece rests on deep midnight-blue velvet with fine, soft fabric texture.
The background falls off into a smooth dark gradient with a soft pool of light
behind the piece and a few faint warm bokeh highlights. Rich, dramatic,
premium feel.""",

    # Soft, romantic look
    "silk_blush": """\
SCENE: The piece rests on a smooth, nearly flat area of blush-pink silk with a
satin sheen; soft folds rise gently around it, never under it. The background is a soft, creamy out-of-focus blush and
ivory gradient. Romantic, delicate, premium feel.""",

    # Clean marketplace-style look (closest to the first version, but with shine)
    "white_studio": """\
SCENE: Seamless pure white studio background with a soft, natural contact
shadow and a faint reflection beneath the piece.""",
}

PROMPT_TEMPLATE = """\
=== RULE 1 - THE JEWELLERY MUST STAY IDENTICAL (most important) ===
This is a real product being sold; the photo must match it exactly.
- Reproduce the exact design: same shape, band, gallery, settings, prongs,
  proportions, cut-outs and metal colour as in the photo.
- Keep EXACTLY the same stones: same number, same positions, same sizes, same
  colours, same cuts. Do NOT add any stone anywhere. Plain polished metal areas
  must stay plain polished metal - never put a stone, pave or engraving on them.
- Do not remove, merge, duplicate, mirror or redesign any part.
- Rigid pieces (rings, bangles, pendants, earrings): keep the same viewing angle
  and the same side of the piece facing the camera as in the photo.
- Flexible pieces (bracelets, chains, necklaces) may be re-arranged to rest
  naturally (RULE 3), but the piece itself must not change - see the
  BRACELETS AND CHAINS rules below.
If you are unsure about a detail, copy what is visible in the photo; never invent.

=== BRACELETS AND CHAINS (only if the piece is a bracelet or chain) ===
Study the bracelet closely before you start: count its links, note the order of
the pattern, how wide it is compared with how long it is, and what its ends
look like. The finished photo must show exactly the same bracelet.
- LENGTH: exactly the same length. Same number of links or segments - count
  them. Never add, remove, repeat or skip a link to make it longer or shorter.
- WIDTH: exactly the same width, and the same width-to-length ratio as in the
  photo. Never make it thinner or more delicate, or wider or chunkier. If the
  width tapers or changes along the bracelet, keep that exactly; if it is even,
  keep it even from end to end.
- THICKNESS: the same depth and solidity of metal; flat links stay flat, rounded
  links stay rounded.
- EVERY LINK: the same size, shape and spacing as in the photo. Links stay rigid:
  the bracelet bends only at the joints between links, the way the real piece
  moves. Never stretch, squash, melt or blur a link to follow a curve.
- PATTERN: the same sequence in the same order (for example S-link, plate,
  S-link, plate...). Do not simplify it, swap it for a similar-looking chain, or
  make it more regular than it is.
- SURFACE: textures, diamond-cut or crosshatch engraving, matte areas, polished
  areas and any openings exactly where they are on each link. Plain links stay
  plain; textured links keep the same texture, scale and direction.
- ENDS AND CLASP: the same end caps, clasp type, size and shape. If one end is
  hidden in the photo, finish it to match the visible end - never invent a
  different or decorative clasp.
- Show the decorated face of the links facing up towards the camera, the same
  side as in the photo, so the design can be read along the whole bracelet.
- SIZE IN THE FRAME: make the bracelet fill the frame only by framing the shot
  closer. Never enlarge, lengthen, widen or thicken the bracelet itself.
- Before finishing, compare with the photo: same link count, same width-to-length
  ratio, same pattern order, same texture, same ends. If anything differs, fix it.

=== RULE 2 - REMOVE EVERYTHING THAT IS NOT THE JEWELLERY ===
Remove the price/QR tag, its label text, string or thread, and any clear plastic
holder, foam, bubble wrap or stand. Also remove any printed text, captions,
weights, logos or watermarks on the photo, and any piece of a neighbouring item
showing at the edges. Nothing of them may remain.

=== RULE 3 - PLACE THE PIECE PROPERLY ===
In the photo the piece may be hanging from its tag, held up, or lying awkwardly.
Place it the way a jeweller would display it for a catalogue:
- It rests on the surface under real gravity, with a soft contact shadow where it
  touches. Never floating, hanging, standing on its end, or draped over a ridge.
- Ring: standing upright on its band, turned slightly (about three-quarter view)
  so the top design faces the camera.
- Bracelet or chain: lying flat and relaxed, decorated face up, in a gentle open
  curve or soft S-shape with its whole length visible from end to end. Keep the
  curve wide and easy so the links are not crowded or foreshortened and the
  true length stays clear. Never coiled tightly, never folded over itself, and
  never a straight vertical strip. Seen from slightly above, so the face of
  every link shows.
- Necklace or pendant: laid in a soft curve with the pendant centred at the front.
- Bangle: standing upright at a slight angle, or lying flat, fully round.
- Earrings: the pair side by side, slightly apart, facing the camera.
- Centre the piece and let it fill about 70-80% of the frame, with even space
  around it. Nothing may be cut off at the edges. Get there by framing the shot,
  never by changing the size or proportions of the piece.

=== RULE 4 - MAKE IT BEAUTIFUL ===
{scene}
add good finishing touches: subtle reflections, soft shadows, gentle highlights, and a natural, realistic look. The piece must look like a professional product photo."""


def build_prompt(style: str | None = None) -> str:
    return PROMPT_TEMPLATE.format(scene=STYLES[style or STYLE])

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

# QR settings
# Your tags hold e.g. "LRG-1807/GWT-2.040/NWT-1.950/SWT-0.090//8LVAVH/92//USV".
# The file is named after the first part ("LRG-1807").
USE_FIRST_PART = True
# A read only counts if the ID looks like this (guards against misreads).
# Set to None to accept anything.
QR_ID_PATTERN = r"^[A-Za-z]{1,6}-\d+$"          # supplier tags: LRG-1807/GWT-.../USV
# Tags printed by Odoo carry only the item's 6-character barcode (e.g. "ufgiyL").
# Those are accepted too, and checked against Odoo when it can be reached.
ODOO_BARCODE_PATTERN = r"^[A-Za-z0-9]{6}$"
QR_TIME_LIMIT_SEC = 60    # give up on a photo after this long

# ----------------------------------------------------------------------------
# QR reading
# ----------------------------------------------------------------------------
import zxingcpp

_tls = threading.local()   # one detector per worker thread


def _wechat_detector():
    if not hasattr(_tls, "wechat"):
        try:
            _tls.wechat = cv2.wechat_qrcode.WeChatQRCode()
        except Exception:
            _tls.wechat = None
    return _tls.wechat


def qr_to_id(text: str) -> str:
    text = text.strip()
    return text.split("/")[0].strip() if USE_FIRST_PART else text


def is_odoo_tag(text: str) -> bool:
    return bool(re.match(ODOO_BARCODE_PATTERN, (text or "").strip())) and "/" not in text


def _valid(text: str) -> bool:
    qid = qr_to_id(text)
    if not qid:
        return False
    if QR_ID_PATTERN is None or re.match(QR_ID_PATTERN, qid):
        return True
    if is_odoo_tag(text):
        try:
            import odoo_link
            exists = odoo_link.barcode_exists(qid)
        except Exception:
            exists = None
        return exists is not False        # unknown to Odoo -> treat as a misread
    return False


def _decode(gray: np.ndarray) -> str | None:
    wc = _wechat_detector()
    if wc:
        for t in wc.detectAndDecode(gray)[0]:
            if t and _valid(t):
                return t.strip()
    for r in zxingcpp.read_barcodes(gray, formats=zxingcpp.BarcodeFormat.QRCode, try_rotate=True):
        if r.text and _valid(r.text):
            return r.text.strip()
    return None


def _candidate_regions(gray: np.ndarray, top: int = 8):
    """Find small, dense, roughly square patches (QR tags) in a large photo."""
    h, w = gray.shape
    f = 4
    small = cv2.resize(gray, (w // f, h // f), interpolation=cv2.INTER_AREA)
    grad = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    boxes = []
    for i in range(1, n):
        x, y, bw_, bh, area = stats[i]
        if bw_ < 8 or bh < 8 or not (0.4 < bw_ / bh < 2.5):
            continue
        score = area / (bw_ * bh) * min(area, 4000)
        boxes.append((score, x * f, y * f, bw_ * f, bh * f))
    boxes.sort(reverse=True)
    return [b[1:] for b in boxes[:top]]


def _enhanced_versions(crop: np.ndarray):
    """Upscale + sharpen + threshold variants; rescues small or slightly soft QRs."""
    for sc in (2, 2.5, 3, 4, 1.5):
        up = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        for amt in (0, 1.5, 3):
            v = up if amt == 0 else cv2.addWeighted(
                up, 1 + amt, cv2.GaussianBlur(up, (0, 0), max(1, sc)), -amt, 0)
            yield v
            yield cv2.adaptiveThreshold(v, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, int(31 * sc) | 1, 5)


def read_qr(img: Image.Image, time_limit: float | None = None) -> str | None:
    """Return the raw QR text, or None. DSLR photos are big and the QR is small."""
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    start = time.time()

    # 1) whole image, quick
    h, w = gray.shape
    for max_side in (2400, None):
        g = gray
        if max_side and max(h, w) > max_side:
            s = max_side / max(h, w)
            g = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        if (t := _decode(g)):
            return t

    # 2) find likely QR patches, crop, enlarge, sharpen
    for x, y, bw, bh in _candidate_regions(gray):
        pad = int(max(bw, bh) * 0.25) + 30
        crop = gray[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad]
        for v in _enhanced_versions(crop):
            v = cv2.copyMakeBorder(v, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
            if (t := _decode(v)):
                return t
            if time.time() - start > (time_limit or QR_TIME_LIMIT_SEC):
                return None
    return None


def safe_filename(qr_text: str) -> str:
    """Keep the QR ID exactly, only replacing characters Windows forbids in filenames."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", qr_text).strip(" .")
    return name[:150] or "unnamed"


# ----------------------------------------------------------------------------
# AI generation
# ----------------------------------------------------------------------------
def make_client():
    load_dotenv(BASE_DIR / ".env")
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("No API key. Put  GEMINI_API_KEY=your_key  in the .env file next to this script.")
    from google import genai
    return genai.Client(api_key=key)


def _box_from_mask(mask: np.ndarray, min_frac: float, dilate: int):
    """Bounding box (x0, y0, x1, y1) of the main blobs in a mask, or None."""
    mask = cv2.dilate(mask, np.ones((dilate, dilate), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    biggest = st[1:, 4].max()
    keep = [st[i] for i in range(1, n) if st[i][4] >= min_frac * biggest]
    return (min(k[0] for k in keep), min(k[1] for k in keep),
            max(k[0] + k[2] for k in keep), max(k[1] + k[3] for k in keep))


def find_jewellery_box(rgb: np.ndarray):
    """Locate the piece in the full photo. Returns (x0, y0, x1, y1) in pixels."""
    H, W = rgb.shape[:2]
    s = 800 / max(H, W)
    small = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    # estimate the (slightly uneven) backdrop
    bg = cv2.resize(small, (64, max(1, int(64 * h / w))), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(bg, 9), (w, h), interpolation=cv2.INTER_LINEAR)

    # 1) gold / coloured stones: much more saturated than the backdrop. This
    #    ignores the white QR tag and clear plastic holder, so the zoom is tight.
    sat = (cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 1].astype(np.int16)
           - cv2.cvtColor(bg, cv2.COLOR_RGB2HSV)[..., 1].astype(np.int16))
    sat_mask = ((sat > 40) * 255).astype(np.uint8)
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    box = None
    if cv2.countNonZero(sat_mask) > 0.002 * h * w:
        box = _box_from_mask(sat_mask, min_frac=0.03, dilate=9)

    # 2) silver / white gold (not saturated): anything that differs from the
    #    backdrop (this may include the tag, so the zoom is looser)
    if box is None:
        diff = np.abs(small.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
        mask = ((diff > 45) * 255).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        box = _box_from_mask(mask, min_frac=0.05, dilate=15)

    if box is None:
        return None
    return tuple(v / s for v in box)


def square_zoom(img: Image.Image, box=None) -> Image.Image:
    """Square (1:1) crop centred on the jewellery, zoomed so the piece fills
    the frame with ZOOM_MARGIN breathing room. Pads with edge colour if the
    square would go past the photo border, so it is always exactly 1:1.
    `box` (x0, y0, x1, y1) is the piece when it was found another way."""
    rgb = np.array(img.convert("RGB"))
    H, W = rgb.shape[:2]
    if box is None:
        box = find_jewellery_box(rgb) if CROP_TO_JEWELLERY else None
    if box is None:                      # not found: use the whole photo
        box = (0, 0, W, H)
        side = max(W, H)
    else:
        side = max(box[2] - box[0], box[3] - box[1]) * ZOOM_MARGIN
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = int(side)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad
        y0 += pad
    sq = Image.fromarray(rgb[y0:y0 + side, x0:x0 + side])
    if sq.width < MIN_UPLOAD_PX:         # small crop: enlarge so details are clear
        sq = sq.resize((MIN_UPLOAD_PX, MIN_UPLOAD_PX), Image.LANCZOS)
    sq.thumbnail((MAX_UPLOAD_PX, MAX_UPLOAD_PX), Image.LANCZOS)
    return sq


FRAME_PROMPT = """\
This product photo shows one jewellery piece (a ring, bracelet, chain, bangle,
pendant, earrings...). It may be held in a hand, lying on foam, a box or a
stand, with a price tag or QR label attached and a busy room behind it.
Find the jewellery piece itself - not the tag or label, string, hand, foam,
box, stand or anything else.
Return JSON only:
{"type": "ring|bracelet|chain|necklace|bangle|pendant|earrings|other",
 "box_2d": [ymin, xmin, ymax, xmax],
 "centre_line": [[y, x], ...]}
box_2d tightly encloses the whole piece, normalised to 0-1000.
For a bracelet, chain or necklace, centre_line traces its middle from the very
tip of one end (including the clasp) to the very tip of the other, following
its shape, as 6 to 14 points normalised to 0-1000; otherwise give []."""
FLEXIBLE = {"bracelet", "chain", "necklace"}


def ai_frame(client, img: Image.Image) -> tuple[Image.Image | None, str]:
    """Frame the piece with Gemini's help. Returns (square image, how) or
    (None, reason) to fall back to the colour method."""
    import json as _json
    import group_split as gs
    from google.genai import types
    small = img.convert("RGB")
    small.thumbnail((gs.TRACE_PX, gs.TRACE_PX))
    data = None
    for model in gs.TRACE_MODELS:
        try:
            r = client.models.generate_content(
                model=model, contents=[small, FRAME_PROMPT],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
            data = _json.loads(r.text)
            break
        except Exception:
            continue
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return None, "no answer"
    kind = str(data.get("type") or "other").lower()
    W, H = img.size
    line = data.get("centre_line") or []
    if kind in FLEXIBLE and len(line) >= 2:
        try:
            piece = {"line": [[min(max(float(x) / 1000, 0), 1), min(max(float(y) / 1000, 0), 1)] for y, x in line],
                     "width": 0.08, "label": kind}
        except (TypeError, ValueError):
            piece = None
        if piece:
            piece = gs.fit_widths(img, [piece])[0]
            cut = gs.cut_along(img, piece)
            return _pad_square(cut), kind
    box = data.get("box_2d") or []
    try:
        ymin, xmin, ymax, xmax = [float(v) for v in box]
    except (TypeError, ValueError):
        return None, "no box"
    x0, x1 = sorted((xmin / 1000 * W, xmax / 1000 * W))
    y0, y1 = sorted((ymin / 1000 * H, ymax / 1000 * H))
    if x1 - x0 < 0.02 * W or y1 - y0 < 0.02 * H:
        return None, "box too small"
    return square_zoom(img, (x0, y0, x1, y1)), kind


def _pad_square(img: Image.Image) -> Image.Image:
    """Centre a cut-out piece on a square of its own background colour."""
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = tuple(int(v) for v in np.median(edge, axis=0))
    side = int(max(h, w) * 1.12)
    sq = Image.new("RGB", (side, side), bg)
    sq.paste(img.convert("RGB"), ((side - w) // 2, (side - h) // 2))
    if sq.width < MIN_UPLOAD_PX:
        sq = sq.resize((MIN_UPLOAD_PX, MIN_UPLOAD_PX), Image.LANCZOS)
    sq.thumbnail((MAX_UPLOAD_PX, MAX_UPLOAD_PX), Image.LANCZOS)
    return sq


def prepare_upload(img: Image.Image, name: str | None = None, client=None) -> bytes:
    sq = None
    if AI_FRAMING and client is not None and CROP_TO_JEWELLERY:
        try:
            sq, how = ai_frame(client, img)
        except Exception:
            sq = None
    if sq is None:
        sq = square_zoom(img)
    if SAVE_PREPARED and name:
        PREPARED_DIR.mkdir(parents=True, exist_ok=True)
        sq.save(PREPARED_DIR / f"{name}.jpg", "JPEG", quality=92)
    buf = io.BytesIO()
    sq.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def generate(client, jpeg_bytes: bytes, retries: int = 3, style: str | None = None) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            result = client.interactions.create(
                model=MODEL,
                input=[
                    {"type": "text", "text": build_prompt(style)},
                    {
                        "type": "image",
                        "data": base64.b64encode(jpeg_bytes).decode("utf-8"),
                        "mime_type": "image/jpeg",
                    },
                ],
                response_format={
                    "type": "image",
                    "aspect_ratio": ASPECT_RATIO,
                    "image_size": IMAGE_SIZE,
                },
                generation_config={"thinking_level": THINKING_LEVEL},
            )
            out = getattr(result, "output_image", None)
            if out is None or not getattr(out, "data", None):
                raise RuntimeError("Model returned no image (possibly blocked or text-only reply).")
            return base64.b64decode(out.data)
        except Exception as e:  # network blips, rate limits, etc.
            last_err = e
            if attempt < retries:
                wait = 10 * attempt
                print(f"    attempt {attempt} failed ({e}); retrying in {wait}s")
                time.sleep(wait)
    raise RuntimeError(f"Generation failed after {retries} attempts: {last_err}")


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
DRY_RUN = False
NO_QR_OUTPUT_DIR = OUTPUT_DIR / "no_qr"
OLD_OUTPUT_DIR = OUTPUT_DIR / "old"
LOG_FIELDS = ["time", "source", "qr_id", "status", "output", "note"]

_log_lock = threading.Lock()
_claim_lock = threading.Lock()     # stops two workers making the same item twice
_claimed: set[str] = set()


def _noop(stage: str, **info) -> None:
    """Default progress callback. The dashboard passes its own to show live stages."""


def log(row: dict):
    if DRY_RUN:
        return
    with _log_lock:
        new = not LOG_FILE.exists()
        with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"time": datetime.now().isoformat(timespec="seconds"), **row})


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while True:
        p = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not p.exists():
            return p
        i += 1


def _retry_fs(fn, *args, tries: int = 6):
    """Windows briefly locks files that are being viewed; retry instead of failing."""
    for i in range(tries):
        try:
            return fn(*args)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.3 * (i + 1))


def move(src: Path, folder: Path, new_stem: str | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dest = unique_path(folder / f"{new_stem or src.stem}{src.suffix.lower()}")
    _retry_fs(shutil.move, str(src), str(dest))
    return dest


def retire_output(out_path: Path) -> None:
    """Move an existing AI image to output/old/ (timestamped) before it is replaced."""
    if out_path.exists():
        OLD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = unique_path(OLD_OUTPUT_DIR / f"{out_path.stem}_{stamp}.jpg")
        _retry_fs(shutil.move, str(out_path), str(dest))


def pending_files() -> list[Path]:
    INPUT_DIR.mkdir(exist_ok=True)
    return sorted(
        p for p in INPUT_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def is_stable(p: Path) -> bool:
    """Skip files still being copied from the camera/card."""
    try:
        s1 = p.stat().st_size
        time.sleep(0.5)
        return s1 == p.stat().st_size and s1 > 0
    except FileNotFoundError:
        return False


def to_srgb(img: Image.Image) -> Image.Image:
    """Convert to standard sRGB colour. iPhones save photos in Display P3; read
    as if they were sRGB, their colours (and the gold) come out flat and dull."""
    icc = img.info.get("icc_profile")
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            if "srgb" not in (ImageCms.getProfileDescription(src) or "").lower():
                return ImageCms.profileToProfile(img.convert("RGB"), src, ImageCms.createProfile("sRGB"),
                                                 outputMode="RGB")
        except Exception:
            pass
    return img.convert("RGB")


def load_photo(path: Path) -> Image.Image:
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)
        img.load()
    return to_srgb(img)


def find_original(name: str) -> Path | None:
    """Original photo for an item: input/done/<name>.* or input/no_qr/<name>.*"""
    for folder in (INPUT_DIR / "done", INPUT_DIR / "no_qr"):
        if folder.exists():
            for p in folder.iterdir():
                if p.is_file() and p.stem == name and p.suffix.lower() in IMAGE_EXTS:
                    return p
    return None


def _render(client, img: Image.Image, name: str, out_path: Path, on_stage,
            style: str | None = None) -> None:
    """Frame -> AI retouch -> save. The previous image (if any) goes to output/old/."""
    on_stage("framing", name=name)
    payload = prepare_upload(img, name, client)
    on_stage("retouching", name=name)
    data = generate(client, payload, style=style)
    result = Image.open(io.BytesIO(data)).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    retire_output(out_path)
    result.save(out_path, "JPEG", quality=JPEG_QUALITY)


def _claim(key: str, out_path: Path | None = None) -> bool:
    with _claim_lock:
        if key in _claimed or (out_path is not None and out_path.exists()):
            return False
        _claimed.add(key)
        return True


def _release(key: str) -> None:
    with _claim_lock:
        _claimed.discard(key)


def process_without_qr(path: Path, img: Image.Image, client, on_stage=_noop) -> dict:
    """No QR found: still make the AI image, named after the original photo
    (e.g. output/no_qr/_DSC0010.jpg) so you can rename it to the QR ID yourself.
    The original goes to input/no_qr/ with the same name."""
    NO_QR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # keep the AI image and the original paired under the same, unused name
    stem, i = path.stem, 1
    while True:
        taken = ((NO_QR_OUTPUT_DIR / f"{stem}.jpg").exists()
                 or (INPUT_DIR / "no_qr" / f"{stem}{path.suffix.lower()}").exists())
        if not taken and _claim(f"no_qr/{stem}"):
            break
        i += 1
        stem = f"{path.stem}_{i}"
    out_path = NO_QR_OUTPUT_DIR / f"{stem}.jpg"
    try:
        _render(client, img, stem, out_path, on_stage)
    except Exception as e:
        print(f"    FAILED: {e} -> input/failed/")
        log({"source": path.name, "qr_id": "", "status": "failed", "output": "", "note": f"no QR; {e}"})
        move(path, INPUT_DIR / "failed")
        return {"status": "failed", "name": stem, "error": str(e)}
    finally:
        _release(f"no_qr/{stem}")
    orig = move(path, INPUT_DIR / "no_qr", stem)
    print(f"    saved output/no_qr/{out_path.name}  (original -> input/no_qr/{orig.name})")
    log({"source": path.name, "qr_id": "", "status": "no_qr_generated",
         "output": f"no_qr/{out_path.name}", "note": f"rename to QR ID manually | style={STYLE}"})
    return {"status": "no_qr", "name": stem, "output": f"no_qr/{out_path.name}"}


def process(path: Path, client, dry_run: bool = False, on_stage=_noop) -> dict:
    """Run one new photo through the whole pipeline. Returns a result dict:
    status = done | no_qr | duplicate | failed | dry_run"""
    print(f"- {path.name}")
    try:
        img = load_photo(path)
    except Exception as e:
        print(f"    cannot open: {e}")
        log({"source": path.name, "qr_id": "", "status": "unreadable", "output": "", "note": str(e)})
        if not dry_run:
            move(path, INPUT_DIR / "failed")
        return {"status": "failed", "error": f"Could not open this file: {e}"}

    on_stage("reading_qr")
    qr = read_qr(img)
    if not qr:
        print("    no QR code found - generating anyway; rename it manually")
        on_stage("no_qr")
        if dry_run:
            return {"status": "dry_run"}
        return process_without_qr(path, img, client, on_stage)

    qid = qr_to_id(qr)
    name = safe_filename(qid)
    note = f"full QR: {qr} | style={STYLE}"
    print(f"    QR ID: {qid}" + (f"  (filename: {name})" if name != qid else ""))
    on_stage("qr", qr_id=qid, full_qr=qr)
    out_path = OUTPUT_DIR / f"{name}.jpg"

    if dry_run:
        return {"status": "dry_run", "qr_id": qid, "name": name}

    if not _claim(name, out_path):
        print("    already have an image for this item -> input/duplicates/")
        log({"source": path.name, "qr_id": qid, "status": "duplicate", "output": out_path.name, "note": note})
        move(path, INPUT_DIR / "duplicates", name)
        return {"status": "duplicate", "qr_id": qid, "name": name, "output": out_path.name}

    try:
        _render(client, img, name, out_path, on_stage)
    except Exception as e:
        print(f"    FAILED: {e} -> input/failed/")
        log({"source": path.name, "qr_id": qid, "status": "failed", "output": "", "note": str(e)})
        move(path, INPUT_DIR / "failed", name)
        return {"status": "failed", "qr_id": qid, "name": name, "error": str(e)}
    finally:
        _release(name)

    done = move(path, INPUT_DIR / "done", name)
    print(f"    saved output/{out_path.name}  (original -> input/done/{done.name})")
    log({"source": path.name, "qr_id": qid, "status": "ok", "output": out_path.name, "note": note})
    return {"status": "done", "qr_id": qid, "name": name, "output": out_path.name}


def redo_one(src: Path, client, style: str | None = None, on_stage=_noop) -> dict:
    """Regenerate one item from its original (input/done or input/no_qr).
    The previous AI image is kept in output/old/."""
    name = src.stem
    no_qr = src.parent == INPUT_DIR / "no_qr"
    out_path = (NO_QR_OUTPUT_DIR if no_qr else OUTPUT_DIR) / f"{name}.jpg"
    style = style or STYLE
    print(f"- {name} (redo, style: {style})")
    key = f"no_qr/{name}" if no_qr else name
    if not _claim(key):
        return {"status": "failed", "name": name, "error": "This item is already being processed."}
    try:
        _render(client, load_photo(src), name, out_path, on_stage, style=style)
    except Exception as e:
        print(f"    FAILED: {e}")
        log({"source": src.name, "qr_id": name, "status": "failed", "output": "", "note": str(e)})
        return {"status": "failed", "name": name, "error": str(e)}
    finally:
        _release(key)
    rel = f"no_qr/{out_path.name}" if no_qr else out_path.name
    print(f"    saved output/{rel}")
    log({"source": src.name, "qr_id": "" if no_qr else name, "status": "redo", "output": rel,
         "note": f"style={style}"})
    return {"status": "no_qr" if no_qr else "done", "name": name, "output": rel}


def redo(client, ids: list[str]) -> None:
    """CLI: regenerate every item in input/done, or only the IDs / file names given."""
    done_dir = INPUT_DIR / "done"
    originals = sorted(p for p in done_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS
                       and re.fullmatch(r".+_\d+", p.stem) is None)   # skip _2 copies
    if ids:
        originals = []
        for i in ids:
            src = find_original(i)
            if src:
                originals.append(src)
            else:
                print(f"- {i}: no original in input/done/ or input/no_qr/")
    for src in originals:
        redo_one(src, client)


def tag_text(qr_id: str, full_qr: str | None = None, weights: dict | None = None) -> str | None:
    """Tag details to store for an item: the full QR text when we have it (scanned
    or pasted), otherwise one built from weights typed by hand, in the same
    'ID/GWT-x/NWT-y/...' form so everything downstream reads it the same way."""
    if full_qr and full_qr.strip():
        full_qr = full_qr.strip()
        if safe_filename(qr_to_id(full_qr)) != safe_filename(qr_id.strip()):
            raise ValueError(f"The ID doesn't match the tag ({qr_to_id(full_qr)}).")
        return full_qr
    parts = []
    for key in ("GWT", "NWT", "SWT", "SOL", "CL"):
        v = str((weights or {}).get(key) or "").strip()
        if v:
            if not re.fullmatch(r"\d+(\.\d+)?", v):
                raise ValueError(f"{key} must be a number, like 2.040.")
            parts.append(f"{key}-{v}")
    return "/".join([qr_id.strip()] + parts) if parts else None


def set_tag_details(name: str, full_qr: str | None = None, weights: dict | None = None,
                    how: str = "hand") -> str:
    """Add or replace the tag details (weights) of a finished item."""
    if not (OUTPUT_DIR / f"{name}.jpg").exists():
        raise FileNotFoundError(f"{name} isn't in the collection.")
    text = tag_text(name, full_qr, weights)
    if not text:
        raise ValueError("Scan the tag, paste its QR text or type at least one weight.")
    log({"source": f"{name}.jpg", "qr_id": name, "status": "details", "output": f"{name}.jpg",
         "note": f"full QR: {text} | tag details added ({how})"})
    return text


def assign_qr_id(stem: str, qr_id: str, overwrite: bool = False,
                 full_qr: str | None = None, weights: dict | None = None,
                 how: str = "hand") -> str:
    """Give a no-QR item its QR ID: output/no_qr/<stem>.jpg -> output/<ID>.jpg and
    input/no_qr/<stem>.* -> input/done/<ID>.*  Returns the final file name stem.
    full_qr (scanned/pasted) or weights (typed) keep the tag details with it."""
    if qr_id and "/" in qr_id and not full_qr:          # full QR text pasted into the ID box
        full_qr, qr_id = qr_id, qr_to_id(qr_id)
    details_text = tag_text(qr_id, full_qr, weights) if qr_id.strip() else None
    name = safe_filename(qr_id.strip())
    if not qr_id.strip():
        raise ValueError("Type the QR ID first.")
    src_out = NO_QR_OUTPUT_DIR / f"{stem}.jpg"
    if not src_out.exists():
        raise FileNotFoundError(f"{stem} is no longer waiting for a QR ID.")
    dest_out = OUTPUT_DIR / f"{name}.jpg"
    with _claim_lock:
        if name in _claimed:
            raise FileExistsError(f"{name} is being processed right now. Try again in a minute.")
        if dest_out.exists() and not overwrite:
            raise FileExistsError(f"{name} already has a finished image.")
        retire_output(dest_out)
        _retry_fs(shutil.move, str(src_out), str(dest_out))

    # pair the original photo with the new name so --redo works later
    no_qr_dir, done_dir = INPUT_DIR / "no_qr", INPUT_DIR / "done"
    if no_qr_dir.exists():
        for p in list(no_qr_dir.iterdir()):
            if p.is_file() and p.stem == stem and p.suffix.lower() in IMAGE_EXTS:
                old = find_original(name)
                if old is not None and old.parent == done_dir:
                    move(old, INPUT_DIR / "replaced")
                move(p, done_dir, name)
    prep = PREPARED_DIR / f"{stem}.jpg"
    if prep.exists():
        _retry_fs(os.replace, str(prep), str(PREPARED_DIR / f"{name}.jpg"))
    note = f"QR ID added by hand (was no_qr/{stem}.jpg)"
    if details_text:
        note = f"full QR: {details_text} | {note}; details: {how}"
    log({"source": f"{stem}.jpg", "qr_id": name, "status": "assigned", "output": dest_out.name,
         "note": note})
    return name


def _rename(src: Path, dest: Path) -> None:
    """Rename, also when only the capital letters change: the Mac's disk sees
    Xw65pb.jpg and Xw65Pb.jpg as the same file, so go through a temporary name."""
    tmp = src.with_name(src.name + ".renaming")
    _retry_fs(os.replace, str(src), str(tmp))
    _retry_fs(os.replace, str(tmp), str(dest))


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def change_qr_id(old: str, qr_id: str, full_qr: str | None = None, weights: dict | None = None,
                 how: str = "hand", overwrite: bool = False) -> str:
    """Correct the QR ID of a finished piece: output/<old>.jpg -> output/<new>.jpg,
    with its original, the framed square and earlier versions renamed too.
    The old tag details belonged to the wrong tag, so they are not carried over;
    the new tag's details (scanned, pasted or typed) can be given instead.
    With overwrite, a finished photo already under the new ID is replaced: it
    moves to output/old/ and its original to input/replaced/, as with Regenerate.
    Returns the new name."""
    if qr_id and "/" in qr_id and not full_qr:          # full QR text pasted into the ID box
        full_qr, qr_id = qr_id, qr_to_id(qr_id)
    if not (qr_id or "").strip():
        raise ValueError("Type the correct QR ID first.")
    name = safe_filename(qr_id.strip())
    if name == old:
        raise ValueError(f"{old} is already its QR ID.")
    details_text = tag_text(qr_id, full_qr, weights)
    src_out, dest_out = OUTPUT_DIR / f"{old}.jpg", OUTPUT_DIR / f"{name}.jpg"
    if not src_out.exists():
        raise FileNotFoundError(f"{old} isn't in the collection.")
    case_only = name.lower() == old.lower()             # e.g. Xw65pb -> Xw65Pb
    with _claim_lock:
        for key in (old, name):
            if key in _claimed:
                raise FileExistsError(f"{key} is being processed right now. Try again in a minute.")
        replaced = dest_out.exists() and not _same_file(src_out, dest_out)
        if replaced and not overwrite:
            raise FileExistsError(f"{name} already has a finished photo. Replace it with this one, or "
                                  "keep it and delete this photo instead.")
        if replaced:
            retire_output(dest_out)                  # the replaced photo is kept in output/old
        _rename(src_out, dest_out)
    done_dir = INPUT_DIR / "done"
    if replaced:                                     # its original makes way for this piece's
        theirs = find_original(name)
        if theirs is not None and theirs.parent == done_dir:
            move(theirs, INPUT_DIR / "replaced")
    original = find_original(old)
    if original is not None and original.parent == done_dir:
        if case_only:
            _rename(original, done_dir / f"{name}{original.suffix.lower()}")
        else:
            move(original, done_dir, name)
    prep = PREPARED_DIR / f"{old}.jpg"
    if prep.exists():
        _rename(prep, PREPARED_DIR / f"{name}.jpg")
    if OLD_OUTPUT_DIR.exists():                         # earlier versions follow the piece
        pattern = re.compile(re.escape(old) + r"(_\d{8}-\d{6}(?:_\d+)?\.jpg)")
        for f in list(OLD_OUTPUT_DIR.iterdir()):
            m = pattern.fullmatch(f.name)
            if m:
                target = OLD_OUTPUT_DIR / f"{name}{m.group(1)}"
                _rename(f, target if case_only else unique_path(target))
    note = f"QR ID changed from {old}" + ("; replaced the earlier photo of this ID" if replaced else "")
    if details_text:
        note = f"full QR: {details_text} | {note}; details: {how}"
    log({"source": f"{old}.jpg", "qr_id": name, "status": "renamed", "output": dest_out.name, "note": note})
    return name


def run_once(client, dry_run: bool) -> int:
    files = [p for p in pending_files() if is_stable(p)]
    for p in files:
        process(p, client, dry_run)
    return len(files)


def main():
    global DRY_RUN, STYLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true", help="keep watching input/ for new photos")
    ap.add_argument("--dry-run", action="store_true", help="only read QR codes; no AI calls, no file moves")
    ap.add_argument("--redo", nargs="*", metavar="QR_ID",
                    help="regenerate from originals in input/done (all, or only the IDs given)")
    ap.add_argument("--style", choices=sorted(STYLES), help=f"override STYLE (default: {STYLE})")
    ap.add_argument("--prepare-only", action="store_true",
                    help="only make the zoomed 1:1 squares in prepared/ (free, no AI, nothing moved)")
    args = ap.parse_args()
    DRY_RUN = args.dry_run
    if args.style:
        STYLE = args.style

    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    if args.prepare_only:
        files = [p for d in (INPUT_DIR, INPUT_DIR / "done", INPUT_DIR / "no_qr") if d.exists()
                 for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        for p in files:
            with Image.open(p) as im:
                img = ImageOps.exif_transpose(im)
                img.load()
            prepare_upload(img, p.stem)
            print(f"- prepared/{p.stem}.jpg")
        print(f"Done. {len(files)} square(s) in {PREPARED_DIR}")
        return

    try:
        client = None if args.dry_run else make_client()
    except RuntimeError as e:
        sys.exit(str(e))

    if args.redo is not None:
        redo(client, args.redo)
        return

    if not args.watch or args.dry_run:
        n = run_once(client, args.dry_run)
        print(f"Done. {n} photo(s) processed." if n else "No photos in input/.")
        return

    print(f"Watching {INPUT_DIR} - drop photos in. Ctrl+C to stop.")
    try:
        while True:
            run_once(client, args.dry_run)
            time.sleep(WATCH_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
