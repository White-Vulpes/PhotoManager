"""
Short 1080p product videos of a piece (rings, bracelets...) made from its
retouched photo with Gemini Omni Flash. The motion and mood come from your own
"video styles" (prompts you write in the dashboard); the rules below are always
added so the jewellery itself never changes.

Videos are saved in videos/ as <file>.mp4 with a <file>.json beside it that
records the piece, the style and the settings used.
"""

import base64
import json
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import jewel_photos as jp

# Settings
VIDEO_MODEL = "gemini-omni-1.2-flash"
# Used while Google answers "not found" for VIDEO_MODEL on this API key (checked again hourly)
FALLBACK_MODEL = "gemini-omni-flash-preview"
RESOLUTION = "1080p"
ASPECTS = {"9:16": "Tall · reels & status", "16:9": "Wide · website"}
DURATIONS = [4, 6, 8, 10]                  # seconds
MAX_SECONDS = 10                           # the longest this model makes (it refuses more)
USD_PER_SECOND = 0.104                     # approximate price at 1080p, for the estimate shown
VIDEO_DIR = jp.BASE_DIR / "videos"
STYLES_FILE = jp.BASE_DIR / "video_styles.json"

RULES = """\
Make a short luxury product video for a jewellery shop from the attached photo
of a real piece that is for sale.
- THE JEWELLERY MUST STAY SAME NO CHANGES DO NOT IMAGINE in every frame: the same design, shape,
  proportions, metal colour, texture and engraving, and exactly the same stones
  (same number, positions, sizes, cuts and colours). Never add, remove, merge
  or change a stone or any detail. The piece must never bend, melt or morph.
- Keep it the hero of the frame, sharp and well lit, never cut off.
- One continuous shot with no cuts unless the style below asks for them.
- No people, hands or models unless the style below asks for them.
- No text, captions, logos or watermarks. No dialogue or voice-over.

STYLE AND MOTION:
{prompt}"""

# A couple of starting points; edit or replace them in the dashboard.
DEFAULT_STYLES = [
    {"id": "turntable", "name": "Slow turntable",
     "prompt": "The piece turns slowly and smoothly through a full rotation on the same "
               "surface, as if on a hidden turntable. The camera stays still. Soft studio "
               "light; sparkles glint on the stones as they catch the light. Calm, elegant, "
               "soft ambient music."},
    {"id": "light-sweep", "name": "Light sweep",
     "prompt": "The camera slowly pushes in towards the piece while a soft beam of light "
               "sweeps across it from left to right, making the gold gleam and the stones "
               "sparkle. Shallow depth of field, gentle bokeh. Luxurious and quiet, soft "
               "piano music."},
]

_styles_lock = threading.Lock()


# --- Styles (your prompts) ---------------------------------------------------
def load_styles() -> list[dict]:
    try:
        data = json.loads(STYLES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (FileNotFoundError, ValueError):
        pass
    return [dict(s) for s in DEFAULT_STYLES]


def _save_styles(styles: list[dict]) -> None:
    tmp = STYLES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(styles, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STYLES_FILE)


def save_style(name: str, prompt: str, style_id: str | None = None) -> dict:
    name, prompt = (name or "").strip()[:60], (prompt or "").strip()[:4000]
    if not name:
        raise ValueError("Give the style a name.")
    if len(prompt) < 10:
        raise ValueError("Write the prompt for this style.")
    with _styles_lock:
        styles = load_styles()
        style = next((s for s in styles if s["id"] == style_id), None) if style_id else None
        if style is None:
            style = {"id": uuid.uuid4().hex[:8]}
            styles.append(style)
        style.update(name=name, prompt=prompt)
        _save_styles(styles)
    return style


def delete_style(style_id: str) -> None:
    with _styles_lock:
        styles = [s for s in load_styles() if s["id"] != style_id]
        _save_styles(styles)


def get_style(style_id: str) -> dict | None:
    return next((s for s in load_styles() if s["id"] == style_id), None)


# --- Generation ------------------------------------------------------------------
def build_prompt(prompt: str) -> str:
    return RULES.format(prompt=prompt.strip())


def estimate_usd(duration: int) -> float:
    return round(USD_PER_SECOND * duration, 2)


def generate(client, photo: Path, prompt: str, aspect: str = "9:16", duration: int = 8,
             retries: int = 2) -> bytes:
    """MP4 bytes of a video made from the photo, following the prompt."""
    if aspect not in ASPECTS:
        raise ValueError("Choose tall (9:16) or wide (16:9).")
    if not 3 <= int(duration) <= MAX_SECONDS:
        raise ValueError(f"Videos can be 3 to {MAX_SECONDS} seconds long.")
    image = base64.b64encode(Path(photo).read_bytes()).decode("utf-8")
    last = None
    for model in _models_to_try():
        try:
            return _generate_with(client, model, image, prompt, aspect, duration, retries)
        except Exception as e:
            last = e
            if not _is_not_found(e):
                break
            _unavailable[model] = time.time() + 3600        # don't ask for it again for an hour
    raise RuntimeError(friendly_error(last))


_unavailable: dict[str, float] = {}     # model -> time until which it is skipped
last_model = VIDEO_MODEL                # the model that made the latest video


def _models_to_try() -> list[str]:
    models = [m for m in dict.fromkeys([VIDEO_MODEL, FALLBACK_MODEL]) if m]
    ready = [m for m in models if _unavailable.get(m, 0) < time.time()]
    return ready or models[-1:]


def _is_not_found(e) -> bool:
    t = str(e)
    return "404" in t and "not found" in t.lower()


def _generate_with(client, model, image, prompt, aspect, duration, retries) -> bytes:
    global last_model
    last = None
    for attempt in range(1, retries + 1):
        try:
            result = client.interactions.create(
                model=model,
                input=[
                    {"type": "text", "text": build_prompt(prompt)},
                    {"type": "image", "data": image, "mime_type": "image/jpeg"},
                ],
                response_format={"type": "video", "aspect_ratio": aspect, "resolution": RESOLUTION,
                                 "duration": f"{int(duration)}s", "delivery": "uri"},
                generation_config={"video_config": {"task": "image_to_video"}},
            )
            data = _video_bytes(client, getattr(result, "output_video", None))
            last_model = model
            return data
        except Exception as e:
            last = e
            if re.search(r"Error code: 4\d\d", str(e)) and "429" not in str(e):
                break                                   # a request the model refuses: retrying won't help
            if attempt < retries:
                time.sleep(15 * attempt)
    raise last


def friendly_error(e) -> str:
    """The model's own message, without the HTTP wrapping."""
    text = str(e)
    m = re.search(r"'message':\s*'([^']+)'", text) or re.search(r'"message":\s*"([^"]+)"', text)
    msg = m.group(1) if m else text
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "Google's video service is busy or the usage limit was reached. Try again in a few minutes."
    return f"The video couldn't be made: {msg}"


def _video_bytes(client, out) -> bytes:
    if out is None:
        raise RuntimeError("The model returned no video (it may have been blocked).")
    if getattr(out, "data", None):
        return base64.b64decode(out.data)
    uri = getattr(out, "uri", None)
    if not uri:
        raise RuntimeError("The model returned no video.")
    name = "files/" + re.split(r"/files/", uri)[-1].split(":")[0].split("?")[0]
    for _ in range(90):                                   # wait until the file is ready
        f = client.files.get(name=name)
        state = getattr(getattr(f, "state", None), "name", str(getattr(f, "state", "")))
        if state == "ACTIVE":
            break
        if state == "FAILED":
            raise RuntimeError("The video file failed on Google's side.")
        time.sleep(2)
    data = client.files.download(file=uri)
    return data if isinstance(data, (bytes, bytearray)) else bytes(data)


def save(data: bytes, name: str, kind: str, style: dict, aspect: str, duration: int) -> dict:
    """Write videos/<name>--<style>--<time>.mp4 and its .json; returns the meta."""
    VIDEO_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", style["name"].lower()).strip("-")[:30] or "video"
    base = f"{jp.safe_filename(name)}--{slug}--{stamp}"
    (VIDEO_DIR / f"{base}.mp4").write_bytes(data)
    meta = {"file": f"{base}.mp4", "name": name, "kind": kind, "style_id": style["id"],
            "style": style["name"], "prompt": style["prompt"], "aspect": aspect,
            "duration": duration, "resolution": RESOLUTION, "model": last_model,
            "created": time.time()}
    (VIDEO_DIR / f"{base}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def list_videos() -> list[dict]:
    if not VIDEO_DIR.exists():
        return []
    out = []
    for j in VIDEO_DIR.glob("*.json"):
        try:
            meta = json.loads(j.read_text(encoding="utf-8"))
        except ValueError:
            continue
        mp4 = VIDEO_DIR / meta.get("file", "")
        if mp4.is_file():
            meta["size"] = mp4.stat().st_size
            out.append(meta)
    out.sort(key=lambda m: m.get("created", 0), reverse=True)
    return out


def rename_piece(old: str, new: str) -> None:
    """A photo with no QR got its ID: its videos now belong to that ID."""
    for j in VIDEO_DIR.glob("*.json") if VIDEO_DIR.exists() else []:
        try:
            meta = json.loads(j.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if meta.get("name") == old and meta.get("kind") == "no_qr":
            meta.update(name=new, kind="piece")
            j.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
