"""
Atelier - dashboard for the jewellery photo pipeline.

    python dashboard.py

Opens http://127.0.0.1:8765 in your browser. Upload photos there (or copy them
into input/ as before); each one is read for its QR tag, framed, retouched by
Nano Banana 2.1 and saved to output/<QR_ID>.jpg, with live progress.

Settings come from .env:
    ATELIER_PASSWORD=...     require this password to sign in (always set it on a server)
    ATELIER_PRODUCTION=1     run the production web server (waitress), secure cookies
    ATELIER_HOST / ATELIER_PORT   where to listen (default 127.0.0.1:8765)
"""

import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import threading
import time
import uuid
import webbrowser
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from flask import (Flask, abort, jsonify, redirect, request, send_file,
                   send_from_directory, session)
from PIL import Image, ImageOps

try:                                    # iPhone photos (HEIC) for "Scan tag"
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

import catalogue
import details as det
import group_split
import jewel_photos as jp
import jewel_video as jv
import odoo_link

load_dotenv(jp.BASE_DIR / ".env")
HOST = os.environ.get("ATELIER_HOST", "127.0.0.1")
PORT = int(os.environ.get("ATELIER_PORT", "8765"))
PRODUCTION = os.environ.get("ATELIER_PRODUCTION") == "1"
PASSWORD = os.environ.get("ATELIER_PASSWORD", "")
WORKERS = 2                 # photos processed at the same time
SCAN_INTERVAL_SEC = 2
CACHE_DIR = jp.BASE_DIR / ".cache"
THUMB_DIR = CACHE_DIR / "thumbs"
DETAILS_DIR = CACHE_DIR / "details"
SETTINGS_FILE = CACHE_DIR / "dashboard_settings.json"
UI_FILE = jp.BASE_DIR / "dashboard" / "index.html"
LOGIN_FILE = jp.BASE_DIR / "dashboard" / "login.html"

# How each style is shown in the dashboard (label + a swatch that hints at the scene)
STYLE_META = {
    "ivory_marble": ("Ivory marble", "linear-gradient(135deg,#f7f3ec 0%,#efe4d6 55%,#e9d3cf 100%)"),
    "dark_velvet": ("Midnight velvet", "linear-gradient(135deg,#1d2440 0%,#121628 60%,#3a3020 100%)"),
    "silk_blush": ("Blush silk", "linear-gradient(135deg,#f6e3e3 0%,#ecc9cb 50%,#f8efe9 100%)"),
    "white_studio": ("White studio", "linear-gradient(135deg,#ffffff 0%,#f3f3f3 70%,#e4e4e4 100%)"),
}

app = Flask(__name__, static_folder=None)
lock = threading.RLock()


# ----------------------------------------------------------------------------
# Sign-in
# ----------------------------------------------------------------------------
def _secret_key() -> str:
    if os.environ.get("ATELIER_SECRET"):
        return os.environ["ATELIER_SECRET"]
    f = CACHE_DIR / "secret_key"
    try:
        return f.read_text().strip()
    except FileNotFoundError:
        CACHE_DIR.mkdir(exist_ok=True)
        key = secrets.token_hex(32)
        f.write_text(key)
        return key


app.config.update(
    SECRET_KEY=_secret_key(),
    SESSION_COOKIE_NAME="atelier_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=PRODUCTION,          # https only on the server
    PERMANENT_SESSION_LIFETIME=timedelta(days=30),
    MAX_CONTENT_LENGTH=200 * 1024 * 1024,
)
_failed_logins: dict[str, list[float]] = {}
LOGIN_WINDOW_SEC, LOGIN_MAX_FAILS = 15 * 60, 8
PUBLIC_ENDPOINTS = {"login_page", "login_submit", "logout"}


def _auth_token() -> str:
    # changes whenever the password changes, which signs everyone out
    return hashlib.sha256(f"atelier:{PASSWORD}".encode()).hexdigest()[:40]


def _client_ip() -> str:
    # Caddy sets X-Real-IP to the visitor's address (from Cloudflare)
    return request.headers.get("X-Real-IP") or request.remote_addr or "?"


def _same_origin() -> bool:
    origin = request.headers.get("Origin")
    if not origin:
        return True
    host = (request.headers.get("X-Forwarded-Host") or request.host or "").split(":")[0]
    return (urlparse(origin).hostname or "") == host


@app.before_request
def guard():
    if request.method == "POST" and not _same_origin():
        return jsonify(error="Blocked a request from another website."), 403
    if not PASSWORD or request.endpoint in PUBLIC_ENDPOINTS:
        return None
    if hmac.compare_digest(session.get("auth", ""), _auth_token()):
        return None
    if request.path.startswith("/api/"):
        return jsonify(error="Please sign in again.", login=True), 401
    return redirect("/login")


@app.after_request
def no_store(resp):
    if request.path.startswith("/api/") or request.path in ("/", "/login"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/login")
def login_page():
    if not PASSWORD or hmac.compare_digest(session.get("auth", ""), _auth_token()):
        return redirect("/")
    return send_file(LOGIN_FILE, max_age=0)


@app.post("/login")
def login_submit():
    ip, now_ = _client_ip(), time.time()
    fails = [t for t in _failed_logins.get(ip, []) if now_ - t < LOGIN_WINDOW_SEC]
    if len(fails) >= LOGIN_MAX_FAILS:
        _failed_logins[ip] = fails
        return redirect("/login?locked=1")
    if PASSWORD and hmac.compare_digest(request.form.get("password", "").encode(), PASSWORD.encode()):
        _failed_logins.pop(ip, None)
        session.clear()
        session.permanent = True
        session["auth"] = _auth_token()
        return redirect("/")
    fails.append(now_)
    _failed_logins[ip] = fails
    time.sleep(0.6)                                    # slow down guessing
    return redirect("/login?error=1")


@app.get("/logout")
def logout():
    session.clear()
    return redirect("/login")
jobs: dict[str, dict] = {}          # job id -> job
by_file: dict[str, str] = {}        # input file name (lower) -> job id while it waits / runs
seen_sizes: dict[str, int] = {}     # input file name -> size at last scan (copy-in-progress check)
pool = ThreadPoolExecutor(max_workers=WORKERS)
video_pool = ThreadPoolExecutor(max_workers=1)   # videos take a minute or two each; one at a time
client = None
client_error = None


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
def load_settings():
    try:
        s = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        if s.get("style") in jp.STYLES:
            jp.STYLE = s["style"]
    except Exception:
        pass


def save_settings():
    CACHE_DIR.mkdir(exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({"style": jp.STYLE}), encoding="utf-8")


# ----------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------
def make_thumb(src: Path, key: str) -> str | None:
    try:
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im.draft("RGB", (640, 640))          # fast JPEG downscale
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((480, 480))
            im.save(THUMB_DIR / f"{key}.jpg", "JPEG", quality=85)
        return f"/thumb/{key}.jpg"
    except Exception:
        return None


def low_res_note(path: Path) -> str | None:
    """A warning for photos too small for good results (usually a WhatsApp copy)."""
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        return None
    if max(w, h) >= jp.LOW_RES_PX:
        return None
    return (f"Low resolution ({w}×{h}): probably a WhatsApp or screenshot copy. "
            "Upload the original photo from the phone for much better detail.")


def new_job(kind: str, **fields) -> dict:
    jid = uuid.uuid4().hex[:10]
    job = {
        "id": jid, "kind": kind, "file": None, "name": "", "qr_id": None, "full_qr": None,
        "status": "queued", "stage": "queued", "error": None, "output": None,
        "created": time.time(), "started": None, "finished": None, "thumb": None,
        "style": jp.STYLE, "submitted": False,
    }
    job.update(fields)
    jobs[jid] = job
    return job


def make_hook(job: dict):
    def hook(stage: str, **info):
        with lock:
            job["stage"] = stage
            if stage == "qr":
                job["qr_id"] = info.get("qr_id")
                job["full_qr"] = info.get("full_qr")
            elif stage == "retouching":
                name = info.get("name")
                if name and (jp.PREPARED_DIR / f"{name}.jpg").exists():
                    job["thumb"] = f"/files/prepared/{name}.jpg?v={int(time.time())}"
    return hook


def run_job(job: dict):
    with lock:
        job["status"] = "working"
        job["started"] = time.time()
        job["stage"] = "reading_qr" if job["kind"] == "new" else "framing"
    try:
        if job["kind"] == "new":
            res = jp.process(jp.INPUT_DIR / job["file"], client, False, make_hook(job))
        else:
            res = jp.redo_one(Path(job["src"]), client, job.get("style"), make_hook(job))
    except Exception as e:                                  # never leave a file stuck
        res = {"status": "failed", "error": str(e)}
        stuck = jp.INPUT_DIR / (job.get("file") or "")
        if job["kind"] == "new" and stuck.is_file():
            try:
                jp.move(stuck, jp.INPUT_DIR / "failed")
            except Exception:
                pass
    with lock:
        job["status"] = res.get("status", "failed")
        job["stage"] = job["status"]
        job["error"] = res.get("error")
        job["finished"] = time.time()
        job["name"] = res.get("name") or job["name"]
        job["qr_id"] = res.get("qr_id") or job["qr_id"]
        if res.get("output"):
            job["output"] = res["output"]
            if job["status"] in ("done", "no_qr"):
                job["thumb"] = f"/files/output/{res['output']}?v={int(time.time())}"
        if job.get("file"):
            by_file.pop(job["file"].lower(), None)


# Video jobs are also kept on disk (videos/.pending/<job>.json) until they finish,
# so a restart of the dashboard never loses one: unfinished ones start again.
PENDING_VIDEO_DIR = jv.VIDEO_DIR / ".pending"
PENDING_FIELDS = ("name", "video_kind", "style_id", "style", "aspect", "duration", "thumb", "created",
                  "mode", "parent", "scene", "scene_name")


def _pending_file(job: dict) -> Path:
    return PENDING_VIDEO_DIR / f"{job['id']}.json"


def queue_video(job: dict) -> None:
    PENDING_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    _pending_file(job).write_text(json.dumps({k: job.get(k) for k in PENDING_FIELDS}), encoding="utf-8")
    video_pool.submit(run_video_job, job)


def resume_videos() -> int:
    """Start again the videos that were still being made when the dashboard stopped."""
    if not PENDING_VIDEO_DIR.exists():
        return 0
    n = 0
    for f in sorted(PENDING_VIDEO_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime):
        try:
            saved = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            f.unlink(missing_ok=True)
            continue
        f.unlink(missing_ok=True)
        with lock:
            job = new_job("video", **{k: saved.get(k) for k in PENDING_FIELDS if k != "created"},
                          submitted=True, video=None, resumed=True)
        print(f"  resuming video of {job['name']} ({job['style']})", flush=True)
        queue_video(job)
        n += 1
    return n


class _Done(Exception):
    def __init__(self, res):
        self.res = res


def _extend_video(job: dict) -> dict:
    parent = jv.get_video(job["parent"])
    if parent is None:
        raise RuntimeError("The video to extend is no longer there.")
    if client is None:
        raise RuntimeError(client_error or "The AI isn't connected.")
    data = jv.extend(client, jv.VIDEO_DIR / parent["file"], job["scene"], job["duration"],
                     interaction_id=parent.get("interaction_id"), video_seconds=parent.get("duration") or 0)
    with lock:
        job["stage"] = "saving"
    meta = jv.save_extension(data, parent, job["scene_name"], job["scene"], job["duration"])
    jp.log({"source": parent["file"], "qr_id": job["name"], "status": "video", "output": f"videos/{meta['file']}",
            "note": f"video extended +{job['duration']}s scene={job['scene_name']}"})
    return {"status": "done", "video": meta["file"]}


def run_video_job(job: dict):
    with lock:
        job["status"], job["stage"], job["started"] = "working", "filming", time.time()
    jp.log({"source": f"{job['name']}.jpg", "qr_id": job["name"], "status": "video_start", "output": "",
            "note": f"video style={job.get('style')} {job['aspect']} {job['duration']}s"
                    + (" (resumed after a restart)" if job.get("resumed") else "")})
    try:
        if job.get("mode") == "extend":
            res = _extend_video(job)
            raise _Done(res)
        style = jv.get_style(job["style_id"])
        if style is None:
            raise RuntimeError("That video style was deleted.")
        src = (jp.OUTPUT_DIR if job["video_kind"] == "piece" else jp.NO_QR_OUTPUT_DIR) / f"{job['name']}.jpg"
        if not src.is_file():
            raise RuntimeError("The photo is no longer there.")
        if client is None:
            raise RuntimeError(client_error or "The AI isn't connected.")
        data = jv.generate(client, src, style["prompt"], job["aspect"], job["duration"])
        with lock:
            job["stage"] = "saving"
        meta = jv.save(data, job["name"], job["video_kind"], style, job["aspect"], job["duration"])
        jp.log({"source": src.name, "qr_id": job["name"], "status": "video", "output": f"videos/{meta['file']}",
                "note": f"video style={style['name']} {job['aspect']} {job['duration']}s"})
        res = {"status": "done", "video": meta["file"]}
    except _Done as d:
        res = d.res
    except Exception as e:
        res = {"status": "failed", "error": str(e)}
    with lock:
        job["status"] = job["stage"] = res["status"]
        job["error"] = res.get("error")
        job["video"] = res.get("video")
        job["finished"] = time.time()
    _pending_file(job).unlink(missing_ok=True)
    if res["status"] == "failed":
        jp.log({"source": f"{job['name']}.jpg", "qr_id": job["name"], "status": "failed", "output": "",
                "note": f"video: {res.get('error')}"})


def scanner():
    """Picks up every photo in input/ - uploaded here or copied in by hand."""
    global client, client_error
    while True:
        try:
            if client is None:
                try:
                    client = jp.make_client()
                    client_error = None
                except RuntimeError as e:
                    client_error = str(e)
            current = set()
            for p in jp.pending_files():
                key = p.name.lower()
                current.add(key)
                with lock:
                    job = jobs.get(by_file.get(key, ""))
                    if job and job["submitted"]:
                        continue
                size = p.stat().st_size
                stable = size > 0 and seen_sizes.get(key) == size
                seen_sizes[key] = size
                with lock:
                    if job is None:
                        job = new_job("new", file=p.name, name=p.stem)
                        by_file[key] = job["id"]
                        job["thumb"] = make_thumb(p, job["id"])
                        job["warning"] = low_res_note(p)
                    if client is None or not stable:
                        continue
                    job["submitted"] = True
                pool.submit(run_job, job)
            for k in list(seen_sizes):
                if k not in current:
                    seen_sizes.pop(k, None)
        except Exception as e:
            print("scanner:", e)
        time.sleep(SCAN_INTERVAL_SEC)


# ----------------------------------------------------------------------------
# Library (what is on disk)
# ----------------------------------------------------------------------------
_log_cache = {"mtime": None, "meta": {}, "fail": {}}


def _parse_qr(full: str | None) -> dict:
    out = {}
    for seg in (full or "").split("/"):
        m = re.fullmatch(r"([A-Z]{2,4})-([\d.]+)", seg.strip())
        if m and m.group(1) in ("GWT", "NWT", "SWT", "SOL", "DWT", "CL"):
            out[m.group(1)] = m.group(2)
    return out


def log_meta():
    """Per-item details from log.csv: full QR text (weights) and style used."""
    try:
        mtime = jp.LOG_FILE.stat().st_mtime
    except FileNotFoundError:
        return {}, {}
    if _log_cache["mtime"] == mtime:
        return _log_cache["meta"], _log_cache["fail"]
    meta, fail = {}, {}
    with jp.LOG_FILE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            note = row.get("note") or ""
            out = (row.get("output") or "").replace("\\", "/")
            name = Path(out).stem if out else (row.get("qr_id") or "")
            if row.get("status") == "failed":
                for k in {row.get("qr_id") or "", Path(row.get("source") or "").stem}:
                    if k:
                        fail[k] = re.sub(r"^no QR; ", "", note)[:300]
            if not name:
                continue
            d = meta.setdefault(name, {})
            m = re.search(r"full QR: ([^|]+)", note)
            if m:
                d["full_qr"] = m.group(1).strip()
            m = re.search(r"style=(\w+)", note)
            if m:
                d["style"] = m.group(1)
            if row.get("time"):
                d["time"] = row["time"]
    _log_cache.update(mtime=mtime, meta=meta, fail=fail)
    return meta, fail


def _scan(folder: Path, exts=(".jpg",)):
    if not folder.exists():
        return []
    return [e for e in os.scandir(folder) if e.is_file() and os.path.splitext(e.name)[1].lower() in exts]


def library_version() -> str:
    parts = []
    for folder, exts in ((jp.OUTPUT_DIR, (".jpg",)), (jp.NO_QR_OUTPUT_DIR, (".jpg",)),
                         (jp.INPUT_DIR / "failed", tuple(jp.IMAGE_EXTS)), (jv.VIDEO_DIR, (".json",))):
        for e in _scan(folder, exts):
            st = e.stat()
            parts.append(f"{folder.name}/{e.name}:{int(st.st_mtime)}")
    return str(hash(tuple(sorted(parts))))


def counts() -> dict:
    return {
        "collection": len(_scan(jp.OUTPUT_DIR)),
        "needs_id": len(_scan(jp.NO_QR_OUTPUT_DIR)),
        "failed": len(_scan(jp.INPUT_DIR / "failed", tuple(jp.IMAGE_EXTS))),
    }


_details_lock = threading.Lock()


def tag_texts(names) -> dict:
    """{name: (tag text, where the weights come from)}. Supplier tags carry the
    weights in their QR text; Odoo tags only carry the barcode, so their weights
    come from Odoo."""
    meta, _ = log_meta()
    out, ask = {}, []
    for n in names:
        full = meta.get(n, {}).get("full_qr")
        if _parse_qr(full):
            out[n] = (full, "tag")
        else:
            out[n] = (full, None)
            ask.append(n)
    found = odoo_link.item_details(ask) if ask else {}
    for n, d in (found or {}).items():
        if d["weights"]:
            out[n] = (d["text"], "odoo")
    return out


def _render_details(src: Path, key: str, label: str, full: str | None) -> Path:
    """Cached 'with details' render of src (label + tag weights on the photo),
    redrawn when the photo or its details change."""
    tag = hashlib.sha1(f"{src.stat().st_mtime_ns}|{label}|{full}|{det.BRAND_TEXT}".encode()).hexdigest()[:10]
    dest = DETAILS_DIR / f"{key}.{tag}.jpg"
    with _details_lock:
        if not dest.exists():
            if DETAILS_DIR.exists():
                for old in DETAILS_DIR.iterdir():
                    if old.name.startswith(key + ".") and old != dest:
                        old.unlink(missing_ok=True)
            det.render_to(src, label, full, dest)
    return dest


def details_file(name: str, full: str | None = None) -> Path | None:
    """The 'with details' version of output/<name>.jpg (ID + tag weights on the
    photo), cached until the photo or its tag data changes."""
    src = jp.OUTPUT_DIR / f"{name}.jpg"
    if not name or "/" in name or "\\" in name or ".." in name or not src.is_file():
        return None
    if full is None:
        full = tag_texts([name])[name][0]
    return _render_details(src, name, name, full)


def new_product_label(np: dict) -> str:
    """What a new product (no barcode yet) is called on its photo: its category,
    plus the subcategory when that still fits on one line."""
    label = np.get("category") or "New product"
    if np.get("subcategory") and len(label) + len(np["subcategory"]) <= 22:
        label += f" · {np['subcategory']}"
    return label


def new_product_weights(np: dict) -> dict:
    """The weights entered for a new product, with the net weight worked out."""
    w = dict(np.get("weights") or {})
    if w.get("GWT"):
        less = sum(float(w[k]) for k in NEW_WEIGHT_KEYS[1:] if w.get(k))
        w["NWT"] = f"{float(w['GWT']) - less:.3f}"
    return w


def no_qr_details_file(stem: str) -> Path | None:
    """'With details' version of a no-QR photo saved as a new product: its
    category and the weights entered for it."""
    stem = _safe_key(stem)
    src = jp.NO_QR_OUTPUT_DIR / f"{stem}.jpg" if stem else None
    np = load_new_products().get(stem) if stem else None
    if not src or not src.is_file() or not np:
        return None
    w = new_product_weights(np)
    full = "/".join(["new"] + [f"{k}-{w[k]}" for k in ("GWT", "NWT", "SWT", "SOL", "CL") if w.get(k)])
    return _render_details(src, f"no_qr~{stem}", new_product_label(np), full)


def before_url(name: str) -> str | None:
    p = jp.PREPARED_DIR / f"{name}.jpg"
    if p.exists():
        return f"/files/prepared/{name}.jpg?v={int(p.stat().st_mtime)}"
    return f"/original/{name}" if jp.find_original(name) else None


# ----------------------------------------------------------------------------
# New products (photo has no tag): details are kept here until the piece is
# imported into Odoo, which gives it a barcode; then the photo is renamed to it.
# ----------------------------------------------------------------------------
NEW_PRODUCTS_FILE = jp.BASE_DIR / "new_products.json"
NEW_WEIGHT_KEYS = ("GWT", "SWT", "SOL", "CL")
RESOLVE_EVERY_SEC = 30
_new_lock = threading.Lock()


def load_new_products() -> dict:
    try:
        return json.loads(NEW_PRODUCTS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _save_new_products(data: dict) -> None:
    tmp = NEW_PRODUCTS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, NEW_PRODUCTS_FILE)


def pending_new_products() -> list[dict]:
    """New products whose photo is still waiting in output/no_qr."""
    return [dict(e, stem=s) for s, e in load_new_products().items()
            if (jp.NO_QR_OUTPUT_DIR / f"{s}.jpg").exists()]


def resolve_new_products() -> list[str]:
    """Rename the photos of new products that are now in Odoo to their barcode."""
    pending = pending_new_products()
    if not pending:
        return []
    found = odoo_link.find_refs([p["ref"] for p in pending]) or {}
    done = []
    for p in pending:
        barcode = found.get(p["ref"])
        if not barcode:
            continue
        try:
            jp.assign_qr_id(p["stem"], barcode, how="odoo")
            jv.rename_piece(p["stem"], barcode)
        except Exception as e:
            print(f"new product {p['stem']} -> {barcode}: {e}", flush=True)
            continue
        with _new_lock:
            data = load_new_products()
            data.pop(p["stem"], None)
            _save_new_products(data)
        jp.log({"source": f"{p['stem']}.jpg", "qr_id": barcode, "status": "odoo_new",
                "output": f"{barcode}.jpg", "note": f"new product imported into Odoo ({p['ref']})"})
        done.append(barcode)
    return done


def new_product_resolver():
    while True:
        time.sleep(RESOLVE_EVERY_SEC)
        try:
            resolve_new_products()
        except Exception as e:
            print("new products:", e, flush=True)


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.get("/")
def index():
    return send_file(UI_FILE)


@app.get("/api/state")
def api_state():
    with lock:
        js = sorted(jobs.values(), key=lambda j: j["created"], reverse=True)[:60]
        js = [{k: v for k, v in j.items() if k != "src"} for j in js]
    return jsonify(
        now=time.time(),
        style=jp.STYLE,
        styles=[{"key": k, "label": STYLE_META.get(k, (k.replace("_", " ").title(), ""))[0],
                 "swatch": STYLE_META.get(k, ("", "linear-gradient(135deg,#ddd,#999)"))[1]}
                for k in jp.STYLES],
        api_ready=client is not None,
        auth_enabled=bool(PASSWORD),
        api_error=client_error,
        model=jp.MODEL,
        image_size=jp.IMAGE_SIZE,
        qr_pattern=jp.QR_ID_PATTERN,
        jobs=js,
        counts=counts(),
        library_version=library_version(),
    )


@app.get("/api/library")
def api_library():
    meta, fail = log_meta()
    out_files = _scan(jp.OUTPUT_DIR)
    names = [os.path.splitext(e.name)[0] for e in out_files]
    odoo_photos = odoo_link.photo_status(names, jp.OUTPUT_DIR)
    texts = tag_texts(names)
    collection = []
    for e in out_files:
        name = os.path.splitext(e.name)[0]
        m = meta.get(name, {})
        mt = e.stat().st_mtime
        text, source = texts.get(name, (None, None))
        collection.append({
            "name": name,
            "url": f"/files/output/{e.name}?v={int(mt)}",
            "before": before_url(name),
            "mtime": mt,
            "full_qr": m.get("full_qr") if source != "odoo" else None,
            "weights": _parse_qr(text),
            "weights_from": source,
            "tag_kind": "odoo" if jp.is_odoo_tag(name) else "supplier",
            "style": m.get("style"),
            "has_original": jp.find_original(name) is not None,
            "details_url": f"/files/details/{name}.jpg?v={int(mt)}",
            "in_odoo": None if odoo_photos is None else odoo_photos.get(name) is not None,
            "odoo_photo": (odoo_photos or {}).get(name),
        })
    collection.sort(key=lambda c: c["mtime"], reverse=True)

    needs = []
    new = load_new_products()
    for e in _scan(jp.NO_QR_OUTPUT_DIR):
        stem = os.path.splitext(e.name)[0]
        mt = e.stat().st_mtime
        needs.append({"stem": stem, "url": f"/files/output/no_qr/{e.name}?v={int(mt)}",
                      "before": before_url(stem), "mtime": mt, "new_product": new.get(stem),
                      "has_original": jp.find_original(stem) is not None})
    needs.sort(key=lambda n: n["mtime"])

    failed = []
    for e in _scan(jp.INPUT_DIR / "failed", tuple(jp.IMAGE_EXTS)):
        stem = os.path.splitext(e.name)[0]
        failed.append({"file": e.name, "error": fail.get(stem) or "Processing failed.",
                       "mtime": e.stat().st_mtime})
    failed.sort(key=lambda f: f["mtime"], reverse=True)
    videos = []
    for m in jv.list_videos():
        photo = (jp.OUTPUT_DIR / f"{m['name']}.jpg") if m.get("kind") == "piece" else (jp.NO_QR_OUTPUT_DIR / f"{m['name']}.jpg")
        videos.append({**{k: m.get(k) for k in ("file", "name", "kind", "style", "style_id", "aspect",
                                                 "duration", "resolution", "created", "size", "model", "parent")},
                       "scenes": [sc.get("name") for sc in (m.get("scenes") or [])],
                       "can_extend": int(m.get("duration") or 0) + 3 <= jv.MAX_TOTAL_SECONDS,
                       "url": f"/files/videos/{m['file']}",
                       "poster": (f"/files/output/{'no_qr/' if m.get('kind') != 'piece' else ''}{m['name']}.jpg"
                                  if photo.is_file() else None)})
    return jsonify(collection=collection, needs_id=needs, failed=failed, videos=videos)


# --- Group photos: several pieces side by side, split into one photo each -------
SPLIT_DIR = CACHE_DIR / "splits"
SPLIT_KEEP_HOURS = 24


def _purge_splits():
    if not SPLIT_DIR.exists():
        return
    cutoff = time.time() - SPLIT_KEEP_HOURS * 3600
    for d in SPLIT_DIR.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)


@app.post("/api/split/preview")
def api_split_preview():
    """Trace the pieces in a group photo (Gemini) and show them to check and correct."""
    f = request.files.get("photo")
    if not f:
        return jsonify(error="Choose a group photo first."), 400
    try:
        with Image.open(f.stream) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return jsonify(error="That file couldn't be opened as a photo. Use a JPG or PNG."), 400
    _purge_splits()
    pieces, source = group_split.find_pieces(client, img)
    token = uuid.uuid4().hex[:12]
    d = SPLIT_DIR / token
    d.mkdir(parents=True)
    stem = jp.safe_filename(Path(f.filename or "group").stem) or "group"
    img.save(d / "original.jpg", "JPEG", quality=95)
    shown = img.copy()
    shown.thumbnail((1400, 1400))
    shown.save(d / "display.jpg", "JPEG", quality=88)
    note = low_res_note(d / "original.jpg")
    (d / "meta.json").write_text(json.dumps({"stem": stem, "source": source, "warning": note}), encoding="utf-8")
    return jsonify(token=token, stem=stem, source=source, warning=note, image=f"/files/splits/{token}/display.jpg",
                   size=list(shown.size), pieces=pieces, thumbs=_split_thumbs(d, pieces))


def _split_thumbs(d: Path, pieces: list[dict]) -> list[str]:
    """Cut each piece from the display-size photo for the preview thumbnails."""
    shown = Image.open(d / "display.jpg")
    ver = uuid.uuid4().hex[:6]
    for old in d.glob("thumb-*.jpg"):
        old.unlink(missing_ok=True)
    urls = []
    for i, p in enumerate(pieces):
        cut = group_split.cut_along(shown, p)
        cut.thumbnail((300, 600))
        name = f"thumb-{ver}-{i + 1}.jpg"
        cut.save(d / name, "JPEG", quality=85)
        urls.append(f"/files/splits/{d.name}/{name}")
    return urls


def _split_pieces(body) -> list[dict] | None:
    raw = body.get("pieces")
    if not isinstance(raw, list) or len(raw) > 30:
        return None
    pieces = [group_split.clean_piece(p) for p in raw if isinstance(p, dict)]
    return [p for p in pieces if p]


@app.post("/api/split/cut")
def api_split_cut():
    """New thumbnails after the traces were corrected."""
    body = request.json or {}
    token = _safe_key(body.get("token"))
    d = SPLIT_DIR / (token or "")
    if not token or not (d / "meta.json").is_file():
        return jsonify(error="That group photo has expired. Upload it again."), 404
    pieces = _split_pieces(body)
    if pieces is None:
        return jsonify(error="Something was wrong with the pieces."), 400
    return jsonify(thumbs=_split_thumbs(d, pieces))


@app.post("/api/split/confirm")
def api_split_confirm():
    """Cut each piece from the full-size photo and put it in the queue, one photo each."""
    body = request.json or {}
    token = _safe_key(body.get("token"))
    d = SPLIT_DIR / (token or "")
    if not token or not (d / "meta.json").is_file():
        return jsonify(error="That group photo has expired. Upload it again."), 404
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    pieces = _split_pieces(body)
    if not pieces:
        return jsonify(error="Mark at least one piece."), 400
    original = Image.open(d / "original.jpg")
    jp.INPUT_DIR.mkdir(exist_ok=True)
    saved = []
    for n, p in enumerate(pieces, start=1):
        cut = group_split.cut_along(original, p)
        with lock:
            dest = jp.unique_path(jp.INPUT_DIR / f"{meta['stem']}_b{n}.jpg")
            while dest.name.lower() in by_file:
                dest = jp.unique_path(dest.with_name(f"{dest.stem}_x.jpg"))
            cut.save(dest, "JPEG", quality=95)
            job = new_job("new", file=dest.name, name=dest.stem)
            by_file[dest.name.lower()] = job["id"]
            seen_sizes[dest.name.lower()] = dest.stat().st_size
        job["thumb"] = make_thumb(dest, job["id"])
        job["warning"] = meta.get("warning")
        saved.append(dest.name)
    groups = jp.INPUT_DIR / "groups"                     # keep the group photo for reference
    groups.mkdir(exist_ok=True)
    shutil.copy2(d / "original.jpg", jp.unique_path(groups / f"{meta['stem']}.jpg"))
    shutil.rmtree(d, ignore_errors=True)
    jp.log({"source": f"{meta['stem']} (group)", "qr_id": "", "status": "split", "output": "",
            "note": f"group photo split into {len(saved)} ({meta.get('source')}): " + ", ".join(saved)})
    return jsonify(saved=saved)


@app.get("/files/splits/<token>/<fname>")
def files_splits(token, fname):
    if not _safe_key(token) or not re.fullmatch(r"(display|thumb-[0-9a-f]{6}-\d+)\.jpg", fname):
        abort(404)
    return send_from_directory(SPLIT_DIR / token, fname, max_age=3600)


@app.post("/api/upload")
def api_upload():
    files = request.files.getlist("files")
    saved, skipped, low_res = [], [], []
    jp.INPUT_DIR.mkdir(exist_ok=True)
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in jp.IMAGE_EXTS:
            skipped.append(f.filename)
            continue
        tmp = jp.INPUT_DIR / f".{uuid.uuid4().hex}.uploading"
        f.save(tmp)
        with lock:
            stem = jp.safe_filename(Path(f.filename).stem)
            dest = jp.unique_path(jp.INPUT_DIR / f"{stem}{ext}")
            while dest.name.lower() in by_file:          # name still held by a running job
                dest = jp.unique_path(dest.with_name(f"{dest.stem}_x{ext}"))
            os.replace(tmp, dest)
            job = new_job("new", file=dest.name, name=dest.stem)
            by_file[dest.name.lower()] = job["id"]
            seen_sizes[dest.name.lower()] = dest.stat().st_size   # complete: no copy wait
        job["thumb"] = make_thumb(dest, job["id"])
        job["warning"] = low_res_note(dest)
        saved.append(dest.name)
        if job["warning"]:
            low_res.append(dest.name)
    return jsonify(saved=saved, skipped=skipped, low_res=low_res)


@app.post("/api/style")
def api_style():
    style = (request.json or {}).get("style")
    if style not in jp.STYLES:
        return jsonify(error="Unknown style."), 400
    jp.STYLE = style
    save_settings()
    return jsonify(style=style)


@app.post("/api/redo")
def api_redo():
    body = request.json or {}
    name, style = body.get("name", ""), body.get("style") or jp.STYLE
    if style not in jp.STYLES:
        return jsonify(error="Unknown style."), 400
    if client is None:
        return jsonify(error="Add your API key to the .env file first."), 503
    src = jp.find_original(name)
    if src is None:
        return jsonify(error=f"The original photo for {name} is not in input/done or input/no_qr."), 404
    with lock:
        if any(j["name"] == name and j["kind"] == "redo" and j["status"] in ("queued", "working")
               for j in jobs.values()):
            return jsonify(error=f"{name} is already being regenerated."), 409
        out = (jp.NO_QR_OUTPUT_DIR if src.parent.name == "no_qr" else jp.OUTPUT_DIR) / f"{name}.jpg"
        thumb = (f"/files/output/{'no_qr/' if src.parent.name == 'no_qr' else ''}{name}.jpg"
                 f"?v={int(out.stat().st_mtime)}") if out.exists() else None
        job = new_job("redo", name=name, src=str(src), style=style, submitted=True,
                      qr_id=None if src.parent.name == "no_qr" else name, thumb=thumb)
    pool.submit(run_job, job)
    return jsonify(job=job["id"])


@app.post("/api/scan-tag")
def api_scan_tag():
    """Read the QR code from a close-up photo of a tag (phone camera or file)."""
    f = request.files.get("photo")
    if not f:
        return jsonify(error="Take or choose a photo of the tag first."), 400
    try:
        with Image.open(f.stream) as im:
            img = ImageOps.exif_transpose(im)
            img.load()
    except Exception:
        return jsonify(error="That file couldn't be opened as a photo. Use a JPG or PNG."), 400
    img.thumbnail((3000, 3000))                     # phone photos: plenty for a close-up
    qr = jp.read_qr(img, time_limit=20)
    if not qr:
        return jsonify(error="No QR code could be read in that photo. Move closer so the code "
                             "fills more of the frame, keep it sharp and well lit, and try again."), 422
    return jsonify(full_qr=qr, qr_id=jp.qr_to_id(qr), weights=det.parse_tag(qr))


@app.post("/api/tag-details")
def api_tag_details():
    body = request.json or {}
    try:
        text = jp.set_tag_details(body.get("name", ""), body.get("full_qr"), body.get("weights"),
                                  how=body.get("how") or "hand")
    except (FileNotFoundError, ValueError) as e:
        return jsonify(error=str(e)), 400
    return jsonify(full_qr=text, weights=det.parse_tag(text))


@app.post("/api/assign")
def api_assign():
    body = request.json or {}
    stem, qr_id = body.get("stem", ""), (body.get("qr_id") or "").strip()
    if "/" in qr_id and not body.get("full_qr"):         # full QR text pasted into the ID box
        body["full_qr"], qr_id = qr_id, jp.qr_to_id(qr_id)
    qr_id = odoo_spelling(qr_id)
    try:
        name = jp.assign_qr_id(stem, qr_id, overwrite=bool(body.get("overwrite")),
                               full_qr=body.get("full_qr"), weights=body.get("weights"),
                               how=body.get("how") or "hand")
    except FileExistsError as e:
        return jsonify(error=str(e), conflict=True), 409
    except (FileNotFoundError, ValueError) as e:
        return jsonify(error=str(e)), 400
    jv.rename_piece(stem, name)
    with _new_lock:                     # it had a tag after all: no longer a new product
        data = load_new_products()
        if data.pop(stem, None) is not None:
            _save_new_products(data)
    warn = None
    if jp.is_odoo_tag(qr_id):
        if odoo_link.barcode_exists(qr_id) is False:
            warn = f"Saved, but Odoo has no item with barcode {qr_id}. Check the tag."
    elif jp.QR_ID_PATTERN and not re.match(jp.QR_ID_PATTERN, qr_id):
        warn = f"Saved, but {qr_id} doesn't look like your usual tag format."
    return jsonify(name=name, warning=warn)


def odoo_spelling(qr_id: str) -> str:
    """Odoo tags are case-sensitive: a hand-typed xw65pb becomes Odoo's Xw65Pb
    when exactly one item matches. Anything else is left as typed."""
    if jp.is_odoo_tag(qr_id) and odoo_link.barcode_exists(qr_id) is False:
        return odoo_link.barcode_spelling(qr_id) or qr_id
    return qr_id


@app.post("/api/change-id")
def api_change_id():
    """Correct a finished piece's QR ID (e.g. the wrong tag was scanned or typed)."""
    body = request.json or {}
    old, qr_id = _safe_key(body.get("name")), (body.get("qr_id") or "").strip()
    if not old:
        return jsonify(error="Choose a piece first."), 400
    if "/" in qr_id and not body.get("full_qr"):         # full QR text pasted into the ID box
        body["full_qr"], qr_id = qr_id, jp.qr_to_id(qr_id)
    qr_id = odoo_spelling(qr_id)
    with lock:
        if any(j.get("name") == old and j["status"] in ("queued", "working") for j in jobs.values()):
            return jsonify(error=f"{old} is being worked on right now. Change its ID once that's finished."), 409
    linked = (odoo_link.photo_status([old], jp.OUTPUT_DIR) or {}).get(old)   # before the file moves
    try:
        name = jp.change_qr_id(old, qr_id, full_qr=body.get("full_qr"), weights=body.get("weights"),
                               how=body.get("how") or "hand", overwrite=bool(body.get("overwrite")))
    except FileExistsError as e:
        return jsonify(error=str(e), conflict="processed" not in str(e)), 409
    except (FileNotFoundError, ValueError) as e:
        return jsonify(error=str(e)), 400
    jv.rename_piece(old, name, kind="piece")
    if DETAILS_DIR.exists():
        for f in DETAILS_DIR.glob(f"{old}.*.jpg"):
            f.unlink(missing_ok=True)
    warnings = []
    if linked is not None:                                # the wrong ID is an item in Odoo
        warnings.append(f"{old} is an item in Odoo" + (" and this photo may already be its Design Photo"
                        if linked == "linked" else "") + ". Check that item in Odoo and fix its photo there.")
    if jp.is_odoo_tag(qr_id):
        if odoo_link.barcode_exists(qr_id) is False:
            warnings.append(f"Odoo has no item with barcode {qr_id}. Check the tag.")
    elif jp.QR_ID_PATTERN and not re.match(jp.QR_ID_PATTERN, qr_id):
        warnings.append(f"{qr_id} doesn't look like your usual tag format.")
    return jsonify(name=name, warning=" ".join(warnings) or None)


@app.get("/api/odoo-options")
def api_odoo_options():
    opts = odoo_link.options()
    if opts is None:
        return jsonify(error="Odoo can't be reached right now, so its categories can't be loaded."), 503
    return jsonify(opts)


@app.post("/api/new-product")
def api_new_product():
    """Mark a photo with no tag as a new product, with the details Odoo needs."""
    body = request.json or {}
    stem = _safe_key(body.get("stem"))
    if not stem or not (jp.NO_QR_OUTPUT_DIR / f"{stem}.jpg").exists():
        return jsonify(error="That photo is no longer waiting for a tag."), 404
    weights = {}
    for k in NEW_WEIGHT_KEYS:
        v = str((body.get("weights") or {}).get(k) or "").strip().replace(",", ".")
        if v:
            if not re.fullmatch(r"\d+(\.\d+)?", v):
                return jsonify(error=f"{k} must be a number, like 2.040."), 400
            weights[k] = f"{float(v):.3f}"
    gross = float(weights.get("GWT", 0))
    if gross <= 0:
        return jsonify(error="Enter the gross weight (GWT)."), 400
    if sum(float(weights[k]) for k in NEW_WEIGHT_KEYS[1:] if k in weights) >= gross:
        return jsonify(error="The stone weights add up to more than the gross weight."), 400
    category = str(body.get("category") or "").strip()[:80]
    if not category:
        return jsonify(error="Choose a category."), 400
    purity = body.get("purity")
    try:
        purity = int(purity) if purity not in (None, "") else None
    except (TypeError, ValueError):
        return jsonify(error="Choose a purity from the list."), 400
    with _new_lock:
        data = load_new_products()
        entry = data.get(stem) or {"ref": f"PM-{secrets.token_hex(4).upper()}"}
        entry.update(category=category, subcategory=str(body.get("subcategory") or "").strip()[:80],
                     purity=purity, weights=weights, saved=time.time())
        data[stem] = entry
        _save_new_products(data)
    return jsonify(new_product=entry)


@app.post("/api/new-product/cancel")
def api_new_product_cancel():
    stem = _safe_key((request.json or {}).get("stem"))
    with _new_lock:
        data = load_new_products()
        if stem in data:
            data.pop(stem)
            _save_new_products(data)
    return jsonify(ok=True)


@app.post("/api/retry")
def api_retry():
    fname = Path((request.json or {}).get("file", "")).name
    src = jp.INPUT_DIR / "failed" / fname
    if not fname or not src.is_file():
        return jsonify(error="That file is no longer in input/failed."), 404
    dest = jp.move(src, jp.INPUT_DIR)
    return jsonify(file=dest.name)


# --- Delete (to trash/, with undo) -----------------------------------------
TRASH_DIR = jp.BASE_DIR / "trash"
TRASH_KEEP_DAYS = 30
_trash_lock = threading.Lock()


def _safe_key(s: str) -> str | None:
    s = (s or "").strip()
    if not s or s.startswith(".") or any(c in s for c in '/\\:\0') or ".." in s:
        return None
    return s


def _files_for(kind: str, key: str) -> list[Path]:
    """Every file that belongs to a piece: the retouched image, its original,
    the framed square sent to the AI and earlier versions in output/old."""
    def originals(folder: Path):
        return [p for p in folder.glob("*") if p.is_file() and p.stem == key
                and p.suffix.lower() in jp.IMAGE_EXTS] if folder.exists() else []
    if kind == "failed":
        p = jp.INPUT_DIR / "failed" / key
        return [p] if p.is_file() else []
    if kind == "video":
        mp4 = jv.VIDEO_DIR / key
        if mp4.suffix != ".mp4" or not mp4.is_file():
            return []
        return [mp4] + [j for j in [mp4.with_suffix(".json")] if j.is_file()]
    if kind == "needs_id":
        files = [jp.NO_QR_OUTPUT_DIR / f"{key}.jpg"] + originals(jp.INPUT_DIR / "no_qr")
    else:
        files = [jp.OUTPUT_DIR / f"{key}.jpg"] + originals(jp.INPUT_DIR / "done")
    old = re.compile(re.escape(key) + r"_\d{8}-\d{6}(_\d+)?\.jpg")       # earlier versions
    if jp.OLD_OUTPUT_DIR.exists():
        files += [p for p in jp.OLD_OUTPUT_DIR.iterdir() if old.fullmatch(p.name)]
    files.append(jp.PREPARED_DIR / f"{key}.jpg")
    return [p for p in files if p.is_file()]


def purge_trash():
    """Deleted pieces stay in trash/ for TRASH_KEEP_DAYS, then go for good."""
    if not TRASH_DIR.exists():
        return
    cutoff = time.time() - TRASH_KEEP_DAYS * 86400
    for d in TRASH_DIR.iterdir():
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)


@app.post("/api/delete")
def api_delete():
    body = request.json or {}
    kind, key = body.get("kind"), _safe_key(body.get("key"))
    if kind not in ("piece", "needs_id", "failed", "video") or not key:
        return jsonify(error="Nothing to delete."), 400
    with lock:
        if kind != "video" and any(j.get("name") == key and j["status"] in ("queued", "working")
                                   for j in jobs.values()):
            return jsonify(error=f"{key} is being worked on right now. Delete it once it's finished."), 409
    with _trash_lock:
        files = _files_for(kind, key)
        if not files:
            return jsonify(error=f"{key} is already gone."), 404
        tid = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        dest = TRASH_DIR / tid
        dest.mkdir(parents=True)
        moved = []
        try:
            for i, p in enumerate(files):
                to = dest / f"{i}-{p.name}"
                jp._retry_fs(os.replace, str(p), str(to))
                moved.append({"from": p.relative_to(jp.BASE_DIR).as_posix(), "to": to.name})
        except OSError:                       # a file is busy: put back what was moved
            for m in moved:
                os.replace(dest / m["to"], jp.BASE_DIR / m["from"])
            shutil.rmtree(dest, ignore_errors=True)
            return jsonify(error=f"{key} is in use right now. Try again in a moment."), 409
        (dest / "manifest.json").write_text(json.dumps(
            {"kind": kind, "key": key, "deleted": time.time(), "files": moved}, indent=1), encoding="utf-8")
    if kind in ("piece", "needs_id") and DETAILS_DIR.exists():
        for d in DETAILS_DIR.glob(f"{'no_qr~' if kind == 'needs_id' else ''}{key}.*.jpg"):
            d.unlink(missing_ok=True)
    return jsonify(trash=tid, count=len(moved))


@app.post("/api/undelete")
def api_undelete():
    tid = _safe_key((request.json or {}).get("trash"))
    d = TRASH_DIR / (tid or "")
    if not tid or not (d / "manifest.json").is_file():
        return jsonify(error="That delete can no longer be undone."), 404
    with _trash_lock:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        targets = [(d / f["to"], jp.BASE_DIR / f["from"]) for f in m["files"]]
        clash = next((t for s, t in targets if t.exists()), None)
        if clash:
            return jsonify(error=f"Can't restore: {clash.relative_to(jp.BASE_DIR).as_posix()} "
                                 "exists again (a new photo with the same name)."), 409
        for src, to in targets:
            to.parent.mkdir(parents=True, exist_ok=True)
            jp._retry_fs(os.replace, str(src), str(to))
        (d / "manifest.json").unlink()
        d.rmdir()
    return jsonify(key=m["key"], kind=m["kind"])


@app.get("/api/video-styles")
def api_video_styles():
    return jsonify(styles=jv.load_styles(), aspects=jv.ASPECTS, durations=jv.DURATIONS,
                   usd_per_second=jv.USD_PER_SECOND, resolution=jv.RESOLUTION)


@app.post("/api/video-styles")
def api_video_style_save():
    body = request.json or {}
    try:
        style = jv.save_style(body.get("name"), body.get("prompt"), body.get("id"))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(style=style, styles=jv.load_styles())


@app.post("/api/video-styles/delete")
def api_video_style_delete():
    jv.delete_style(str((request.json or {}).get("id") or ""))
    return jsonify(styles=jv.load_styles())


@app.post("/api/video")
def api_video():
    """Make a video of a piece (finished, or a photo with no QR) in one of your styles."""
    body = request.json or {}
    kind, key = body.get("kind"), _safe_key(body.get("key"))
    if kind not in ("piece", "no_qr") or not key:
        return jsonify(error="Choose a piece first."), 400
    src = (jp.OUTPUT_DIR if kind == "piece" else jp.NO_QR_OUTPUT_DIR) / f"{key}.jpg"
    if not src.is_file():
        return jsonify(error=f"The photo of {key} is no longer there."), 404
    style = jv.get_style(str(body.get("style_id") or ""))
    if style is None:
        return jsonify(error="Choose a video style."), 400
    aspect = body.get("aspect") or "9:16"
    try:
        duration = int(body.get("duration") or 8)
    except (TypeError, ValueError):
        duration = 0
    if aspect not in jv.ASPECTS or not 3 <= duration <= jv.MAX_SECONDS:
        return jsonify(error=f"Choose the shape and a length of 3 to {jv.MAX_SECONDS} seconds."), 400
    if client is None:
        return jsonify(error="Add your API key to the .env file first."), 503
    thumb = f"/files/output/{'no_qr/' if kind == 'no_qr' else ''}{key}.jpg?v={int(src.stat().st_mtime)}"
    with lock:
        job = new_job("video", name=key, video_kind=kind, style_id=style["id"], style=style["name"],
                      aspect=aspect, duration=duration, submitted=True, thumb=thumb, video=None)
    queue_video(job)
    return jsonify(job=job["id"], estimate_usd=jv.estimate_usd(duration))


@app.post("/api/video/extend")
def api_video_extend():
    """Add a new scene to the end of a video. The result is a new video; the original stays."""
    body = request.json or {}
    parent = jv.get_video(_safe_key(body.get("file")) or "")
    if parent is None:
        return jsonify(error="That video is no longer there."), 404
    try:
        seconds = int(body.get("seconds") or 6)
    except (TypeError, ValueError):
        seconds = 0
    total = int(parent.get("duration") or 0)
    if not 3 <= seconds <= jv.MAX_SECONDS:
        return jsonify(error=f"A new scene can be 3 to {jv.MAX_SECONDS} seconds long."), 400
    if total + seconds > jv.MAX_TOTAL_SECONDS:
        return jsonify(error=f"Videos can be at most {jv.MAX_TOTAL_SECONDS} seconds in total; "
                             f"this one is {total} s already."), 400
    style = jv.get_style(str(body.get("style_id") or "")) if body.get("style_id") else None
    scene = (style["prompt"] if style else str(body.get("scene") or "")).strip()[:4000]
    if len(scene) < 10:
        return jsonify(error="Describe the next scene, or choose one of your styles."), 400
    scene_name = style["name"] if style else (str(body.get("scene_name") or "").strip()[:60] or "New scene")
    if client is None:
        return jsonify(error="Add your API key to the .env file first."), 503
    photo = (jp.OUTPUT_DIR if parent.get("kind") == "piece" else jp.NO_QR_OUTPUT_DIR) / f"{parent['name']}.jpg"
    thumb = f"/files/output/{'' if parent.get('kind') == 'piece' else 'no_qr/'}{parent['name']}.jpg" if photo.is_file() else None
    with lock:
        job = new_job("video", mode="extend", name=parent["name"], video_kind=parent.get("kind") or "piece",
                      parent=parent["file"], scene=scene, scene_name=scene_name, style_id=parent.get("style_id"),
                      style=f"{parent.get('style')} + {scene_name}", aspect=parent.get("aspect") or "9:16",
                      duration=seconds, submitted=True, thumb=thumb, video=None)
    queue_video(job)
    return jsonify(job=job["id"], estimate_usd=jv.estimate_usd(seconds))


@app.get("/files/videos/<fname>")
def files_videos(fname):
    if not fname.endswith(".mp4"):
        abort(404)
    return send_from_directory(jv.VIDEO_DIR, fname, mimetype="video/mp4", max_age=3600,
                               as_attachment=request.args.get("download") == "1")


@app.post("/api/catalogue")
def api_catalogue():
    """A PDF of the chosen designs (finished pieces and photos with no QR), several
    to a page, each with its number, ID and weights."""
    body = request.json or {}
    picks = body.get("items") or []
    if not isinstance(picks, list) or not picks:
        return jsonify(error="Choose at least one design."), 400
    if len(picks) > 500:
        return jsonify(error="That's more than 500 designs. Make a few smaller catalogues."), 400
    try:
        per_page = int(body.get("per_page") or 4)
    except (TypeError, ValueError):
        per_page = 0
    if per_page not in catalogue.LAYOUTS:
        return jsonify(error="Choose how many designs go on a page."), 400
    pieces = [_safe_key(i.get("key")) for i in picks if i.get("kind") == "piece"]
    texts = tag_texts([k for k in pieces if k])
    new = load_new_products()
    items = []
    for i in picks:
        key = _safe_key(i.get("key"))
        if not key:
            continue
        if i.get("kind") == "piece":
            src = jp.OUTPUT_DIR / f"{key}.jpg"
            if src.is_file():
                items.append({"path": src, "label": key, "weights": _parse_qr(texts.get(key, (None,))[0])})
        elif i.get("kind") == "no_qr":
            src = jp.NO_QR_OUTPUT_DIR / f"{key}.jpg"
            if src.is_file():
                np = new.get(key)
                items.append({"path": src, "label": new_product_label(np) if np else None,
                              "weights": new_product_weights(np) if np else {}})
    if not items:
        return jsonify(error="None of those photos are there any more."), 404
    title = str(body.get("title") or "").strip()[:60]
    pdf = catalogue.build(items, per_page=per_page, title=title,
                          show_ids=body.get("show_ids", True) is not False,
                          show_weights=body.get("show_weights", True) is not False,
                          numbered=body.get("numbered", True) is not False)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "catalogue"
    stamp = datetime.now().strftime("%Y-%m-%d")
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name=f"{slug}-{stamp}.pdf")


@app.get("/api/download-all")
def api_download_all():
    """ZIP of every finished photo, named by QR ID. ?details=1 puts the ID and
    tag weights on each photo."""
    with_details = request.args.get("details") == "1"
    buf = io.BytesIO()
    files = _scan(jp.OUTPUT_DIR)
    if not files:
        abort(404)
    texts = tag_texts([os.path.splitext(e.name)[0] for e in files]) if with_details else {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # JPEGs don't compress further
        for e in files:
            stem = os.path.splitext(e.name)[0]
            path = details_file(stem, texts[stem][0] or "") if with_details else Path(e.path)
            if path:
                z.write(path, e.name)
    buf.seek(0)
    stamp = datetime.now().strftime("%Y-%m-%d")
    kind = "with-details-" if with_details else ""
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name=f"jewellery-photos-{kind}{stamp}.zip")


def _collection_items() -> list[dict]:
    meta, _ = log_meta()
    return [{"name": os.path.splitext(e.name)[0],
             "full_qr": meta.get(os.path.splitext(e.name)[0], {}).get("full_qr")}
            for e in _scan(jp.OUTPUT_DIR)]


@app.get("/api/odoo-export")
def api_odoo_export():
    """What an Odoo import would contain right now, and why other pieces are left out."""
    p = odoo_link.plan(_collection_items(), pending_new_products())
    report = [{k: v for k, v in e.items() if k != "row"} for e in p["report"]]
    return jsonify(odoo=p["odoo"], counts=p["counts"], report=report)


@app.get("/api/odoo-export.csv")
def api_odoo_export_csv():
    """CSV for Odoo > Inventory > Import from Excel: only pieces not in Odoo yet."""
    p = odoo_link.plan(_collection_items(), pending_new_products())
    if not p["odoo"]["ok"]:
        return jsonify(error=p["odoo"].get("error") or "Odoo can't be reached, so pieces "
                       "already in Odoo can't be left out. Try again in a minute."), 503
    if not p["rows"]:
        return jsonify(error="Nothing new to import: every piece with tag details is already in Odoo."), 404
    jp.log({"source": "odoo-export", "qr_id": "", "status": "odoo_export", "output": "",
            "note": "exported: " + ", ".join(r["Barcode"] or r["PhotoManager Ref"] for r in p["rows"])})
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    return send_file(io.BytesIO(odoo_link.to_csv(p["rows"])), mimetype="text/csv",
                     as_attachment=True, download_name=f"odoo-import-{stamp}.csv")


@app.get("/files/details/<fname>")
def files_details(fname):
    name = fname[:-4] if fname.lower().endswith(".jpg") else fname
    path = details_file(name)
    if path is None:
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=0,
                     as_attachment=request.args.get("download") == "1",
                     download_name=f"{name}.jpg")


@app.get("/files/details/no_qr/<fname>")
def files_details_no_qr(fname):
    stem = fname[:-4] if fname.lower().endswith(".jpg") else fname
    path = no_qr_details_file(stem)
    if path is None:
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=0,
                     as_attachment=request.args.get("download") == "1",
                     download_name=f"{stem}-details.jpg")


@app.get("/files/output/<path:sub>")
def files_output(sub):
    if sub.startswith("old/"):
        abort(404)
    return send_from_directory(jp.OUTPUT_DIR, sub, as_attachment=request.args.get("download") == "1",
                               max_age=0)


@app.get("/files/prepared/<path:sub>")
def files_prepared(sub):
    return send_from_directory(jp.PREPARED_DIR, sub, max_age=0)


@app.get("/thumb/<path:sub>")
def thumb(sub):
    return send_from_directory(THUMB_DIR, sub, max_age=3600)


@app.get("/original/<name>")
def original(name):
    """Fallback 'before' image when no prepared square exists."""
    src = jp.find_original(name)
    if src is None:
        abort(404)
    key = f"orig_{jp.safe_filename(name)}"
    cached = THUMB_DIR / f"{key}.jpg"
    if not cached.exists() or cached.stat().st_mtime < src.stat().st_mtime:
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        img = jp.square_zoom(jp.load_photo(src))
        img.thumbnail((1024, 1024))
        img.save(cached, "JPEG", quality=88)
    return send_file(cached, max_age=0)


def main():
    load_settings()
    jp.INPUT_DIR.mkdir(exist_ok=True)
    for leftover in jp.INPUT_DIR.glob(".*.uploading"):
        leftover.unlink(missing_ok=True)
    purge_trash()
    threading.Thread(target=scanner, daemon=True).start()
    threading.Thread(target=new_product_resolver, daemon=True).start()
    resume_videos()
    url = f"http://{HOST}:{PORT}"
    if PRODUCTION and not PASSWORD:
        print("  WARNING: ATELIER_PASSWORD is not set - anyone who can reach this server can use it.")
    if PRODUCTION:
        from waitress import serve
        print(f"  Atelier (production) listening on {url}", flush=True)
        serve(app, host=HOST, port=PORT, threads=12, channel_timeout=300, ident="atelier")
        return
    print(f"\n  Atelier is running at {url}\n  Keep this window open. Ctrl+C to stop.\n")
    if os.environ.get("ATELIER_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
