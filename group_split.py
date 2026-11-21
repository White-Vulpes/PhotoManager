"""
Split a photo of several pieces laid side by side (e.g. 4-5 bracelets in
parallel) into one photo per piece, so each can be retouched on its own.

How it works (main method): Gemini traces each piece - a line down its middle
from end to end, and its width - which tells touching pieces apart by their
design. The dashboard shows the traces so they can be corrected, then
cut_along() turns each into its own upright photo on a plain background.

The colour method below is the fallback when Gemini cannot be reached:
1. Gold is found by colour (warm hue, strong saturation); the white or grey
   display behind the pieces drops out.
2. The photo is turned so the pieces stand upright and each piece is followed
   row by row, which keeps it whole across folds and shadows and splits pieces
   that touch.
3. Each piece is cut out along its own direction (straightened, upright),
   with a margin, keeping only that piece on a plain background taken from
   the photo, so neighbours, labels and text never reach the AI.

Used by the dashboard's "Split a group photo".
"""

import cv2
import numpy as np
from PIL import Image

# Settings
WORK_PX = 1400                 # detection runs at about this size (long side), cuts at full size
MIN_PIECE_FRAC = 0.004         # a piece covers at least this share of the photo
CORE_FRAC = 0.3                # thickness that counts as "the middle of a piece"
MARGIN_FRAC = 0.18             # margin around each piece, as a share of its width + length mix


def _gold_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    gold = ((h >= 10) & (h <= 38) & (s >= 90) & (v >= 70)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, k)
    return cv2.morphologyEx(gold, cv2.MORPH_OPEN, k)


def _fill_holes(mask: np.ndarray, max_frac: float = 0.0015) -> np.ndarray:
    """Fill the small openings inside links, not the long gaps between pieces."""
    out = mask.copy()
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return out
    limit = max_frac * mask.shape[0] * mask.shape[1]
    for c, hh in zip(cnts, hier[0]):
        if hh[3] >= 0 and cv2.contourArea(c) < limit:          # a hole, and a small one
            cv2.drawContours(out, [c], -1, 255, -1)
    return out


def detect(img: Image.Image) -> tuple[list[np.ndarray], float]:
    """Masks (full size) of each piece, left to right, and the working scale.

    The photo is turned so the pieces stand upright; then each piece is followed
    row by row from one end to the other. Following them (rather than looking
    at connected blobs) keeps a piece whole across folds and shadows that break
    it, and splits two pieces apart where they touch."""
    rgb = np.asarray(img.convert("RGB"))
    H, W = rgb.shape[:2]
    scale = min(1.0, WORK_PX / max(H, W))
    small = cv2.resize(rgb, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    gold = _fill_holes(_gold_mask(bgr))
    if gold.sum() / 255 < MIN_PIECE_FRAC * h * w:
        return [], scale
    angle = _common_direction(gold)
    # turn so the pieces run top to bottom (expanded canvas, nothing cut off)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(rot[0, 0]), abs(rot[0, 1])
    rw, rh = int(h * sin + w * cos), int(h * cos + w * sin)
    rot[0, 2] += rw / 2 - w / 2
    rot[1, 2] += rh / 2 - h / 2
    up = cv2.warpAffine(gold, rot, (rw, rh), flags=cv2.INTER_NEAREST)
    up = cv2.morphologyEx(up, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    labels = _follow_pieces(up)
    if labels is None:
        return [], scale
    back = cv2.invertAffineTransform(rot)
    lab_small = cv2.warpAffine(labels, back, (w, h), flags=cv2.INTER_NEAREST)
    pieces = []
    for k in range(1, int(labels.max()) + 1):
        m = ((lab_small == k) & (gold > 0)).astype(np.uint8) * 255
        if m.sum() / 255 >= MIN_PIECE_FRAC * h * w:
            pieces.append(m)
    full = [cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) if scale < 1 else m for m in pieces]
    return full, scale


def _common_direction(gold: np.ndarray) -> float:
    """Rotation (degrees, for cv2) that makes the pieces stand upright, from the
    thick middles of the pieces (each is long and thin along its piece)."""
    dist = cv2.distanceTransform(gold, cv2.DIST_L2, 5)
    core = (dist > CORE_FRAC * dist.max()).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    angles, weights = [], []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 50:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        pts -= pts.mean(axis=0)
        vals, vecs = np.linalg.eigh(np.cov(pts.T))
        if vals[1] < 4 * max(vals[0], 1e-6):                  # not elongated enough to tell
            continue
        lx, ly = vecs[:, 1]
        a = np.degrees(np.arctan2(lx, ly))                     # angle of the length from vertical
        a = (a + 90) % 180 - 90
        angles.append(a)
        weights.append(stats[i, cv2.CC_STAT_AREA])
    if not angles:
        return 0.0
    order = np.argsort(angles)
    cum = np.cumsum(np.array(weights)[order])
    a = float(np.array(angles)[order][np.searchsorted(cum, cum[-1] / 2)])   # weighted median
    return -a


def _runs(row: np.ndarray, min_w: int = 3) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], (row > 0).astype(np.int8), [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_w]


def _follow_pieces(up: np.ndarray, step: int = 2):
    """Label image (0 = none, 1..K = pieces left to right) for upright pieces."""
    hr, wr = up.shape
    rows = list(range(0, hr, step))
    runs = {y: _runs(up[y]) for y in rows}
    widths = np.array([e - s for y in rows for s, e in runs[y]])
    if len(widths) < 20:
        return None
    wd = float(np.median(widths[widths >= np.percentile(widths, 25)]))   # width of one piece
    if wd < 4:
        return None

    def centres(y):
        out = []
        for s, e in runs[y]:
            k = int(round((e - s) / wd)) if (e - s) > 1.6 * wd else 1   # touching pieces: split evenly
            out += [s + (e - s) * (j + 0.5) / k for j in range(k)]
        return out

    # start where the most pieces are cleanly apart
    good = [(sum(1 for s, e in runs[y] if 0.55 * wd <= e - s <= 1.6 * wd), y) for y in rows
            if 0.1 * hr <= y <= 0.9 * hr]
    best = max(n for n, _ in good) if good else 0
    if best < 2:
        return None
    ys_best = [y for n, y in good if n == best]
    y0 = ys_best[len(ys_best) // 2]
    start = sorted((s + e) / 2 for s, e in runs[y0] if 0.55 * wd <= e - s <= 1.6 * wd)
    K = len(start)
    track = {k: {y0: start[k]} for k in range(K)}
    gap_rows = int(3 * wd / step) + 2                           # how long a piece may vanish (fold, shadow)
    for direction in (1, -1):
        c = list(start)
        v = [0.0] * K
        miss = [0] * K
        alive = [True] * K
        for y in (rows[rows.index(y0) + 1:] if direction == 1 else rows[:rows.index(y0)][::-1]):
            cand = centres(y)
            pred = [c[k] + v[k] * step for k in range(K)]
            pairs = sorted((abs(x - pred[k]), k, i) for k in range(K) if alive[k] for i, x in enumerate(cand)
                           if abs(x - pred[k]) < 0.6 * wd)
            used_k, used_i = set(), set()
            for _, k, i in pairs:
                if k in used_k or i in used_i:
                    continue
                used_k.add(k); used_i.add(i)
                new = cand[i]
                v[k] = 0.85 * v[k] + 0.15 * (new - c[k]) / step
                c[k] = new
                miss[k] = 0
                track[k][y] = new
            for k in range(K):
                if alive[k] and k not in used_k:
                    c[k] = pred[k]
                    miss[k] += 1
                    if miss[k] > gap_rows:
                        alive[k] = False
            if not any(alive):
                break
    # paint: each gold pixel goes to the nearest piece in its row
    labels = np.zeros((hr, wr), np.int32)
    lo = {k: min(t) for k, t in track.items()}
    hi = {k: max(t) for k, t in track.items()}
    keys = {k: np.array(sorted(t)) for k, t in track.items()}
    vals = {k: np.array([track[k][y] for y in keys[k]]) for k in track}
    for y in range(hr):
        xs = np.nonzero(up[y])[0]
        if not len(xs):
            continue
        cs = [(k, float(np.interp(y, keys[k], vals[k]))) for k in range(K) if lo[k] - step <= y <= hi[k] + step]
        if not cs:
            continue
        cx = np.array([x for _, x in cs])
        d = np.abs(xs[:, None] - cx[None, :])
        nearest = d.argmin(axis=1)
        ok = d[np.arange(len(xs)), nearest] < 0.9 * wd
        labels[y, xs[ok]] = np.array([cs[j][0] + 1 for j in nearest[ok]])
    return labels


def _axis_angle(xs, ys) -> float:
    """Direction across the piece (perpendicular to its length), in radians."""
    pts = np.column_stack([xs, ys]).astype(np.float64)
    pts -= pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(pts.T))
    lx, ly = vecs[:, 1]                                           # length direction
    return float(np.arctan2(lx, -ly)) if ly < 0 else float(np.arctan2(-lx, ly))


def cut_out(img: Image.Image, masks: list[np.ndarray], index: int) -> Image.Image:
    """Piece `index` straightened and cropped on a clean background: only this
    piece is kept, so neighbours, labels and text never reach the AI."""
    rgb = np.asarray(img.convert("RGB"))
    m = masks[index]
    ys, xs = np.nonzero(m)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    if rw > rh:                                                   # make the long side vertical
        rw, rh, ang = rh, rw, ang - 90
    pad = MARGIN_FRAC * (rw + 0.15 * rh)
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    out_w, out_h = int(rw + 2 * pad), int(rh + 2 * pad)
    rot[0, 2] += out_w / 2 - cx
    rot[1, 2] += out_h / 2 - cy
    crop = cv2.warpAffine(rgb, rot, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    own = cv2.warpAffine(m, rot, (out_w, out_h), flags=cv2.INTER_NEAREST)
    # the piece's own area: links' openings closed, edges and highlights included
    k_close = max(5, int(rw * 0.35)) | 1
    k_grow = max(3, int(rw * 0.10)) | 1
    own = cv2.morphologyEx(own, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    own = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_grow, k_grow)))
    alpha = cv2.GaussianBlur(own.astype(np.float32) / 255.0, (0, 0), max(1.0, k_grow / 2.0))[..., None]
    # background: the photo's own backdrop colour around this piece, kept plain
    around = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close * 2 + 1,) * 2)) & ~own
    sample = crop[around > 0] if (around > 0).any() else crop.reshape(-1, 3)
    bright = sample[sample.sum(axis=1) >= np.percentile(sample.sum(axis=1), 40)]   # skip shadows and gold
    bg = np.median(bright if len(bright) else sample, axis=0).astype(np.float32)
    out = alpha * crop.astype(np.float32) + (1 - alpha) * bg
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def preview(img: Image.Image, masks: list[np.ndarray], max_px: int = 1100) -> Image.Image:
    """The photo with each found piece outlined and numbered."""
    rgb = np.asarray(img.convert("RGB")).copy()
    H, W = rgb.shape[:2]
    s = min(1.0, max_px / max(H, W))
    small = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    small = np.ascontiguousarray(small)
    t = max(2, int(max(small.shape[:2]) / 350))
    for i, m in enumerate(masks):
        ms = cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else m
        ys, xs = np.nonzero(ms)
        box = cv2.boxPoints(cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))).astype(int)
        cv2.drawContours(small, [box], 0, (212, 175, 90), t)
        top = box[np.argmin(box[:, 1])]
        org = (int(max(6, min(top[0] - 14, small.shape[1] - 40))), int(max(30, top[1] - 10)))
        cv2.circle(small, (org[0] + 12, org[1] - 10), int(16 * t / 2), (20, 18, 14), -1)
        cv2.putText(small, str(i + 1), (org[0] + 3, org[1] - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t / 2, (240, 228, 200), max(1, t // 2 + 1))
    return Image.fromarray(small)


# =============================================================================
# Tracing with Gemini (the main method) and cutting along a traced line
# =============================================================================
# A piece is described by its centre line (points from one end to the other)
# and its width. Gemini traces them, the dashboard lets you correct them, and
# cut_along() turns each one into its own photo. Coordinates in a piece dict:
#   "line": [[x, y], ...]  as fractions of the image width / height (0-1)
#   "width": fraction of the image width
TRACE_MODELS = ["gemini-3.5-flash", "gemini-flash-latest"]
TRACE_PX = 1600                # the photo is sent to Gemini at about this size
TRACE_PROMPT = """\
This photo shows several jewellery pieces (usually bracelets) laid side by side.
They may touch each other or overlap slightly.
Find every separate piece. For each one, trace its centre line from the very tip
of one end (including any clasp or end cap) to the very tip of the other end,
following its shape, as 6 to 14 points [y, x] in order, normalised to 0-1000.
Also give the piece's width as a fraction of the image width.
Pieces that touch are still separate pieces: use the design, the edges, the gaps
in the pattern and the clasps to tell them apart. Two halves of one bracelet with
the same design are one piece. Ignore printed text, hands, fabric, stands and
props. Return JSON only, ordered left to right:
{"pieces": [{"centre_line": [[y, x], ...], "width": 0.08, "label": "short description"}]}"""


def trace(client, img: Image.Image) -> list[dict]:
    """Pieces traced by Gemini (see the note above), left to right."""
    import json as _json
    from google.genai import types
    small = img.convert("RGB")
    small.thumbnail((TRACE_PX, TRACE_PX))
    last = None
    for model in TRACE_MODELS:
        try:
            r = client.models.generate_content(
                model=model, contents=[small, TRACE_PROMPT],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
            data = _json.loads(r.text)
            break
        except Exception as e:                       # model missing or busy: try the next
            last = e
    else:
        raise RuntimeError(f"Gemini could not trace the pieces: {last}")
    items = data if isinstance(data, list) else (data.get("pieces") or [] if isinstance(data, dict) else [])
    pieces = []
    for p in items:
        if not isinstance(p, dict):
            continue
        try:
            line = [[min(max(float(x) / 1000, 0), 1), min(max(float(y) / 1000, 0), 1)]
                    for y, x in p.get("centre_line") or []]
            width = float(p.get("width") or 0)
        except (TypeError, ValueError):
            continue
        if len(line) >= 2 and 0.005 <= width <= 0.6:
            pieces.append({"line": line, "width": width, "label": str(p.get("label") or "")[:60]})
    return sort_pieces(pieces)


def sort_pieces(pieces: list[dict]) -> list[dict]:
    return sorted(pieces, key=lambda p: np.mean([pt[0] for pt in p["line"]]))


def pieces_from_masks(masks: list[np.ndarray]) -> list[dict]:
    """The colour method's pieces as lines (used when Gemini is not available)."""
    out = []
    for m in masks:
        H, W = m.shape
        ys, xs = np.nonzero(m)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
        # the ends are the midpoints of the two short sides
        sides = [(box[i], box[(i + 1) % 4]) for i in range(4)]
        sides.sort(key=lambda s: np.linalg.norm(s[0] - s[1]))
        a, b = (sides[0][0] + sides[0][1]) / 2, (sides[1][0] + sides[1][1]) / 2
        width = min(rw, rh)
        if a[1] > b[1]:
            a, b = b, a
        out.append({"line": [[float(a[0] / W), float(a[1] / H)], [float(b[0] / W), float(b[1] / H)]],
                    "width": float(width / W), "label": ""})
    return sort_pieces(out)


def find_pieces(client, img: Image.Image) -> tuple[list[dict], str]:
    """Gemini's tracing, or the colour method if Gemini cannot be reached."""
    if client is not None:
        try:
            pieces = trace(client, img)
            if pieces:
                return fit_widths(img, pieces), "ai"
        except Exception:
            pass
    masks, _ = detect(img)
    return pieces_from_masks(masks), "colour"


def clean_piece(p: dict) -> dict | None:
    """A piece sent back by the dashboard, checked."""
    try:
        line = [[min(max(float(x), 0), 1), min(max(float(y), 0), 1)] for x, y in p["line"]][:40]
        width = float(p["width"])
    except (KeyError, TypeError, ValueError):
        return None
    if len(line) < 2 or not 0.003 <= width <= 0.8:
        return None
    return {"line": line, "width": width, "label": str(p.get("label") or "")[:60]}


def cut_along(img: Image.Image, piece: dict) -> Image.Image:
    """The piece on its own: the band around its centre line is kept (with soft
    edges), everything else becomes the photo's plain backdrop colour, and the
    result is turned upright and cropped. The piece itself is not bent or
    stretched - only turned."""
    rgb = np.asarray(img.convert("RGB"))
    H, W = rgb.shape[:2]
    pts = np.array([[x * W, y * H] for x, y in piece["line"]], np.float64)
    width = max(4.0, piece["width"] * W)
    band_w = width * 1.0
    # run a little past both ends so clasps and tips are kept
    for i, j in ((0, 1), (-1, -2)):
        d = pts[i] - pts[j]
        n = np.linalg.norm(d)
        if n > 0:
            pts[i] = pts[i] + d / n * band_w * 0.2
    # work in a region around the piece only (fast on large photos)
    pad = int(band_w * 1.2) + 4
    x0, y0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
    x1, y1 = min(W, int(pts[:, 0].max()) + pad), min(H, int(pts[:, 1].max()) + pad)
    roi = rgb[y0:y1, x0:x1].astype(np.float32)
    p = (pts - [x0, y0]).astype(np.int32)
    band = np.zeros(roi.shape[:2], np.uint8)
    cv2.polylines(band, [p], False, 255, thickness=max(2, int(round(band_w))), lineType=cv2.LINE_AA)
    soft = max(1.0, width * 0.03)
    alpha = cv2.GaussianBlur(band.astype(np.float32) / 255.0, (0, 0), soft)[..., None]
    # backdrop colour: the brighter half of what lies just outside the band
    ring = cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(width) | 1,) * 2)) & ~band
    sample = roi[ring > 0] if (ring > 0).any() else roi.reshape(-1, 3)
    lum = sample.sum(axis=1)
    bg = np.median(sample[lum >= np.percentile(lum, 50)], axis=0)
    comp = alpha * roi + (1 - alpha) * bg
    # turn so the piece runs top to bottom, then crop around the band
    v = (p[-1] - p[0]).astype(np.float64)
    h_, w_ = band.shape
    c = (w_ / 2, h_ / 2)

    def turned(angle):
        r = cv2.getRotationMatrix2D(c, angle, 1.0)
        cos, sin = abs(r[0, 0]), abs(r[0, 1])
        nw, nh = int(h_ * sin + w_ * cos) + 2, int(h_ * cos + w_ * sin) + 2
        r[0, 2] += nw / 2 - c[0]
        r[1, 2] += nh / 2 - c[1]
        return r, nw, nh

    ang = float(np.degrees(np.arctan2(v[0], v[1])))
    rot, nw, nh = turned(-ang)
    t = rot[:, :2] @ v
    if abs(t[0]) > abs(t[1]):                          # turned the wrong way: use the other direction
        rot, nw, nh = turned(ang)
    out = cv2.warpAffine(comp, rot, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=tuple(float(b) for b in bg))
    bmask = cv2.warpAffine(band, rot, (nw, nh), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(bmask)
    if not len(xs):
        return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
    m = int(width * 0.35)
    out = out[max(0, ys.min() - m):ys.max() + m + 1, max(0, xs.min() - m):xs.max() + m + 1]
    if out.shape[0] < out.shape[1]:                    # keep it standing upright
        out = np.rot90(out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _dense(line, W, H, n=60):
    pts = np.array([[x * W, y * H] for x, y in line], np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return pts
    s = np.linspace(0, cum[-1], n)
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def fit_widths(img: Image.Image, pieces: list[dict]) -> list[dict]:
    """Work out each piece's width from the photo, not from the tracer's guess
    (which is often far off): measure where the gold ends on each side of the
    centre line, and never let a piece reach past the middle between it and a
    neighbour it runs alongside (touching pieces). The traced width is only a
    fallback."""
    small = img.convert("RGB")
    small.thumbnail((1200, 1200))
    W0, H0 = img.size
    bgr = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)
    gold = _gold_mask(bgr) > 0
    H, W = gold.shape
    dense = [_dense(p["line"], W, H, 80) for p in pieces]
    out = []
    for i, p in enumerate(pieces):
        a = dense[i]
        mid = a[8:-8] if len(a) > 24 else a                       # away from the tapering ends
        # distance from this centre line to each neighbour's, where they run side by side
        near_d = np.full(len(mid), np.inf)
        for j, b in enumerate(dense):
            if j != i:
                d = np.sqrt(((mid[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
                near_d = np.minimum(near_d, d)
        side_by_side = near_d < 0.3 * W
        neighbour = float(np.median(near_d[side_by_side])) if side_by_side.sum() >= len(mid) // 4 else None
        reach = (neighbour / 2 if neighbour else 0.2 * W) * 1.15   # how far to look on each side
        gap = max(2, int((neighbour or p["width"] * W * 1.5) * 0.12))
        widths = []
        for k in range(len(mid)):
            c = mid[k]
            nxt = a[min(len(a) - 1, k + 9)] - a[max(0, k + 7)] if len(a) > 24 else a[-1] - a[0]
            n_ = np.linalg.norm(nxt)
            if n_ == 0:
                continue
            nrm = np.array([-nxt[1], nxt[0]]) / n_
            ext = []
            for sign in (-1, 1):
                last, step = 0, 0
                while step < reach:
                    step += 1
                    x, y = (c + nrm * sign * step).astype(int)
                    if not (0 <= x < W and 0 <= y < H):
                        break
                    if gold[y, x]:
                        last = step
                    elif step - last > gap:
                        break
                ext.append(min(last, neighbour / 2 if neighbour else last))
            if min(ext) > 0:
                widths.append(sum(ext))
        width = p["width"] * W
        if len(widths) >= len(mid) // 3:
            width = float(np.median(widths)) * 1.06                # a little for the soft edges
        if neighbour:
            width = min(width, neighbour)
        out.append(dict(p, width=max(width, 4) / W))
    return out
