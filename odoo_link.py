"""
Link to the Odoo inventory (jewelry.barcode.item) on the same Mac.

* Read-only: the connection is opened with default_transaction_read_only, so
  nothing here can change Odoo data.
* Builds the import file for Odoo's "Inventory > Import from Excel" wizard
  (which also reads CSV) for pieces that are not in Odoo yet.

Set in .env (the Mac mini has this):
    ODOO_DB_DSN=dbname=aurana user=odoo host=localhost
Without it, Odoo checks are simply skipped.
"""

import csv
import io
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# --- How supplier tags map onto Odoo items ---------------------------------
# Tag text: "LRG-5261/GWT-3.840/NWT-3.140/SWT-0.200/CL-0.500/TUVVZP/92//USV"
CATEGORY_BY_PREFIX = {"LRG": "Ladies Ring", "GRG": "Gents Ring"}   # existing Odoo categories
PURITY_BY_TAG = {"92": 9166}                                      # 92 -> 22K
LESS_TYPES = [("SWT", "Stone"), ("SOL", "Solitaire"), ("CL", "Cz")]  # tag weight -> Odoo less type
NET_TOLERANCE = 0.0015                                            # grams

TAG_KEY_BY_LESS = {lt: key for key, lt in LESS_TYPES}               # Odoo less type -> tag key
COLUMNS = ["Barcode", "Item Name", "Category", "Subcategory", "Brand Code", "Purity",
           "Pieces", "Gross Weight", "Less Type 1", "Less Weight 1", "Less Type 2",
           "Less Weight 2", "Less Type 3", "Less Weight 3", "Narration", "Status",
           "PhotoManager Ref", "Photo File"]
# New products (no tag yet) go in with an empty Barcode: Odoo makes one. Their
# narration carries "PhotoManager ref: PM-XXXXXXXX" so PhotoManager can find the
# new item afterwards and rename the photo to its barcode.
REF_LABEL = "PhotoManager ref:"


# --- Database ----------------------------------------------------------------
def _dsn() -> str:
    return os.environ.get("ODOO_DB_DSN", "").strip()


def _connect():
    import psycopg2
    return psycopg2.connect(_dsn(), connect_timeout=3,
                            options="-c default_transaction_read_only=on")


def existing_barcodes(codes) -> set | None:
    """Which of these barcodes exist in Odoo (archived/sold included).
    None when Odoo isn't configured or can't be reached."""
    codes = [c for c in {str(c).strip() for c in codes} if c]
    if not _dsn():
        return None
    if not codes:
        return set()
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT barcode FROM jewelry_barcode_item WHERE barcode = ANY(%s)", (codes,))
            return {r[0] for r in cur.fetchall()}
    except Exception:
        return None


def photo_status(names, folder: Path) -> dict | None:
    """For pieces in Odoo: is PhotoManager's photo their Design Photo yet?
    {name: "linked" | "pending" | None (not in Odoo)}; None if Odoo can't be reached."""
    import hashlib
    from datetime import datetime, timezone
    names = [n for n in {str(n).strip() for n in names} if n]
    if not _dsn():
        return None
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT i.barcode, a.checksum, a.write_date
                  FROM jewelry_barcode_item i
             LEFT JOIN ir_attachment a ON a.res_model = 'jewelry.barcode.item'
                   AND a.res_field = 'image_1920' AND a.res_id = i.id
                 WHERE i.barcode = ANY(%s)""", (names,))
            rows = cur.fetchall()
    except Exception:
        return None
    out = {n: None for n in names}
    for barcode, checksum, write_date in rows:
        f = Path(folder) / f"{barcode}.jpg"
        if not f.exists() or not checksum:
            out[barcode] = "pending"
            continue
        mtime = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).replace(tzinfo=None)
        if write_date and write_date >= mtime:
            out[barcode] = "linked"
        else:
            out[barcode] = "linked" if hashlib.sha1(f.read_bytes()).hexdigest() == checksum else "pending"
    return out


def item_details(barcodes) -> dict | None:
    """Weights of items as Odoo has them, for pieces whose tag (an Odoo tag) only
    carries the barcode. {barcode: {"weights": {"GWT": "4.000", ...}, "text": "...",
    "category", "purity"}}; None if Odoo can't be reached."""
    codes = [c for c in {str(c).strip() for c in barcodes} if c]
    if not _dsn():
        return None
    if not codes:
        return {}
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT i.barcode, i.weight, i.net_weight, c.name, p.name,
                       COALESCE(json_agg(json_build_array(t.name, l.weight))
                                FILTER (WHERE l.id IS NOT NULL), '[]')
                  FROM jewelry_barcode_item i
             LEFT JOIN jewelry_category c ON c.id = i.category
             LEFT JOIN jewelry_purity p ON p.id = i.purity
             LEFT JOIN jewelry_item_less l ON l.item_id = i.id
             LEFT JOIN jewelry_less_type t ON t.id = l.less_type
                 WHERE i.barcode = ANY(%s)
              GROUP BY i.id, c.name, p.name""", (codes,))
            rows = cur.fetchall()
    except Exception:
        return None
    out = {}
    for barcode, gross, net, category, purity, less in rows:
        w = {}
        if gross:
            w["GWT"] = float(gross)
        if net is not None and gross:
            w["NWT"] = float(net)
        for lt, wt in less:
            key = TAG_KEY_BY_LESS.get(lt)
            if key and wt:
                w[key] = w.get(key, 0.0) + float(wt)
        weights = {k: _fmt(v) for k, v in w.items()}
        text = "/".join([barcode] + [f"{k}-{weights[k]}" for k in ("GWT", "NWT", "SWT", "SOL", "CL")
                                     if k in weights])
        out[barcode] = {"weights": weights, "text": text, "category": category, "purity": purity}
    return out


def options() -> dict | None:
    """Categories (with subcategories) and purities, for the new-product form."""
    if not _dsn():
        return None
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT id, name FROM jewelry_category ORDER BY name")
            cats = [{"id": i, "name": n, "subcategories": []} for i, n in cur.fetchall()]
            by_id = {c["id"]: c for c in cats}
            cur.execute("SELECT category_id, name FROM jewelry_subcategory ORDER BY name")
            for cid, n in cur.fetchall():
                if cid in by_id:
                    by_id[cid]["subcategories"].append(n)
            cur.execute("SELECT name, value FROM jewelry_purity ORDER BY value DESC")
            purities = [{"name": n, "value": v} for n, v in cur.fetchall()]
    except Exception:
        return None
    return {"categories": [{"name": c["name"], "subcategories": c["subcategories"]} for c in cats],
            "purities": purities}


def find_refs(refs) -> dict | None:
    """{ref: barcode} for new products that have been imported into Odoo."""
    refs = [r for r in {str(r).strip() for r in refs} if r]
    if not _dsn():
        return None
    if not refs:
        return {}
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("""SELECT barcode, narration FROM jewelry_barcode_item
                            WHERE narration LIKE ANY(%s)""", ([f"%{r}%" for r in refs],))
            rows = cur.fetchall()
    except Exception:
        return None
    out = {}
    for barcode, narration in rows:
        for r in refs:
            if re.search(re.escape(r) + r"\b", narration or ""):
                out[r] = barcode
    return out


def barcode_spelling(code: str) -> str | None:
    """Odoo barcodes are case-sensitive (Xw65Pb is not xw65pb). The barcode as
    Odoo spells it, when exactly one item matches ignoring case; else None."""
    code = (code or "").strip()
    if not _dsn() or not code:
        return None
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT barcode FROM jewelry_barcode_item WHERE lower(barcode) = lower(%s)", (code,))
            rows = [r[0] for r in cur.fetchall()]
    except Exception:
        return None
    return rows[0] if len(rows) == 1 else None


def barcode_exists(code: str) -> bool | None:
    found = existing_barcodes([code])
    return None if found is None else code.strip() in found


def status() -> dict:
    if not _dsn():
        return {"configured": False, "ok": False, "error": "Odoo is not connected (ODOO_DB_DSN not set)."}
    try:
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM jewelry_barcode_item")
            return {"configured": True, "ok": True, "items": cur.fetchone()[0]}
    except Exception as e:
        return {"configured": True, "ok": False, "error": f"Can't reach the Odoo database: {e}".strip()}


# --- Tag parsing ---------------------------------------------------------------
def parse_tag(full_qr: str | None) -> dict:
    """Everything useful on a supplier tag."""
    segs = [s.strip() for s in (full_qr or "").split("/")]
    out = {"id": segs[0] if segs else "", "weights": {}, "purity_tag": None,
           "mcode": None, "code6": None}
    for s in segs[1:]:
        m = re.fullmatch(r"([A-Z]{2,4})-([\d.]+)", s)
        if m:
            out["weights"][m.group(1)] = float(m.group(2))
        elif re.fullmatch(r"\d{2}", s):
            out["purity_tag"] = s
        elif re.fullmatch(r"[A-Z0-9]{6}", s):          # supplier's own tag code
            out["code6"] = s
        elif re.fullmatch(r"[A-Z]{2,3}", s):
            out["mcode"] = s
    return out


def _fmt(w: float) -> str:
    return f"{w:.3f}"


# --- Export --------------------------------------------------------------------
def _new_product_row(p: dict) -> tuple[dict, list[str]]:
    w = {k: float(v) for k, v in (p.get("weights") or {}).items() if v not in (None, "")}
    less = [(lt, w[key]) for key, lt in LESS_TYPES if w.get(key)]
    row = {
        "Barcode": "",                                   # Odoo makes the barcode
        "Item Name": p.get("category") or "New product",          # same as supplier pieces
        "Category": p.get("category") or "",
        "Subcategory": p.get("subcategory") or "",
        "Brand Code": "",
        "Purity": p.get("purity") or "",
        "Pieces": 1,
        "Gross Weight": _fmt(w["GWT"]),
        "Narration": f"New product. {REF_LABEL} {p['ref']}",
        "Status": "Active",
        "PhotoManager Ref": p["ref"],
        "Photo File": f"no_qr/{p['stem']}.jpg",
    }
    for n, (lt, v) in enumerate(less[:3], start=1):
        row[f"Less Type {n}"], row[f"Less Weight {n}"] = lt, _fmt(v)
    warnings = [] if p.get("category") else ["No category chosen."]
    return row, warnings


def plan(items: list[dict], new_products: list[dict] | None = None) -> dict:
    """items: [{name, full_qr}] from the collection; new_products: pieces with no
    tag that were marked as new products. Decides what goes into the Odoo import
    and why the rest doesn't."""
    odoo = status()
    found = existing_barcodes([i["name"] for i in items]) if odoo["ok"] else None
    new_products = new_products or []
    imported = find_refs([p["ref"] for p in new_products]) if odoo["ok"] else None
    rows, report = [], []
    for p in sorted(new_products, key=lambda p: p["stem"]):
        w = {k: _fmt(float(v)) for k, v in (p.get("weights") or {}).items() if v not in (None, "")}
        entry = {"name": p["stem"], "new": True, "weights": w, "warnings": []}
        if imported is not None and p["ref"] in imported:
            entry.update(status="in_odoo", reason=f"In Odoo as {imported[p['ref']]}")
        else:
            row, entry["warnings"] = _new_product_row(p)
            if "GWT" in w:
                gross = float(w["GWT"])
                less = sum(float(w[k]) for k, _ in LESS_TYPES if k in w)
                entry["weights"]["NWT"] = _fmt(gross - less)
            rows.append(row)
            entry.update(status="ready", reason="New product: Odoo will give it a barcode", row=row)
        report.append(entry)
    for it in sorted(items, key=lambda i: i["name"]):
        name, full = it["name"], it.get("full_qr")
        tag = parse_tag(full) if full else None
        w = tag["weights"] if tag else {}
        entry = {"name": name, "weights": {k: _fmt(v) for k, v in w.items()}, "warnings": []}
        if found is not None and name in found:
            entry.update(status="in_odoo", reason="Already in Odoo")
        elif not w.get("GWT"):
            entry.update(status="no_details",
                         reason="No tag details yet. Add them in the dashboard first.")
        else:
            prefix = re.match(r"[A-Za-z]+", name)
            category = CATEGORY_BY_PREFIX.get(prefix.group(0).upper()) if prefix else None
            less = [(lt, w[key]) for key, lt in LESS_TYPES if w.get(key)]
            if "NWT" in w and abs(w["GWT"] - sum(v for _, v in less) - w["NWT"]) > NET_TOLERANCE:
                entry["warnings"].append(
                    f"Tag weights don't add up: GWT {_fmt(w['GWT'])} − less "
                    f"{_fmt(sum(v for _, v in less))} ≠ NWT {_fmt(w['NWT'])}. Odoo will compute "
                    f"net as {_fmt(w['GWT'] - sum(v for _, v in less))}.")
            if not category:
                entry["warnings"].append("Unknown ID prefix, so no category is set.")
            row = {
                "Barcode": name,
                "Item Name": category or name,
                "Category": category or "",
                "Subcategory": "",
                "Brand Code": tag["mcode"] or "",
                "Purity": PURITY_BY_TAG.get(tag["purity_tag"], "") if tag["purity_tag"] else "",
                "Pieces": 1,
                "Gross Weight": _fmt(w["GWT"]),
                "Narration": f"Supplier tag: {full}",
                "Status": "Active",
            }
            for n, (lt, v) in enumerate(less[:3], start=1):
                row[f"Less Type {n}"], row[f"Less Weight {n}"] = lt, _fmt(v)
            rows.append(row)
            entry.update(status="ready", reason="Will be imported", row=row)
        report.append(entry)
    counts = {k: sum(1 for e in report if e["status"] == k) for k in ("ready", "in_odoo", "no_details")}
    return {"odoo": odoo, "rows": rows, "report": report, "counts": counts}


def to_csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in COLUMNS})
    return buf.getvalue().encode("utf-8-sig")       # BOM: opens cleanly in Excel too
