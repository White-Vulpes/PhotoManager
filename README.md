# PhotoManager (Atelier)

Turns DSLR photos of jewellery into finished e-commerce product shots for the
Aurana Gold Odoo store.

For each photo it:

1. reads the QR tag (e.g. `LRG-1807/GWT-2.040/NWT-1.950/...`) and names the
   files after the item ID (`LRG-1807`);
2. crops a 1:1 square zoomed in on the piece so the AI sees full detail;
3. retouches it with Gemini **Nano Banana 2.1** (`gemini-nano-banana-2.1`):
   removes the tag and holder, adds the chosen backdrop and lighting, and keeps
   the piece, its stones and their colours unchanged;
4. saves `output/<ID>.jpg` and moves the original to `input/done/<ID>.<ext>`.

Photos whose QR can't be read are still retouched, saved in `output/no_qr/`,
and wait for you to type their ID in the dashboard.

## Dashboard

```
python dashboard.py
```

Upload photos, watch live progress, add IDs for unreadable tags, compare
before/after, regenerate in another style and download everything as a ZIP.

## Command line

```
python jewel_photos.py              # process everything in input/
python jewel_photos.py --watch      # keep processing new photos
python jewel_photos.py --dry-run    # only read QR codes (free)
python jewel_photos.py --prepare-only   # only make the 1:1 crops (free)
python jewel_photos.py --redo LRG-1807 --style dark_velvet
```

Prompt, styles, image size and zoom are set at the top of `jewel_photos.py`.

## Setup

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
cp .env.example .env                             # add GEMINI_API_KEY and ATELIER_PASSWORD
```

## Production (Mac mini)

Live at https://photo.auranagold.in:

```
Cloudflare Tunnel (~/.cloudflared/config.yml, host photo.auranagold.in)
  -> Caddy filter 127.0.0.1:8090 (~/odoo/funnel/Caddyfile)
  -> Atelier 127.0.0.1:8765 (launchd: com.aurana.photomanager)
```

* Code lives in `/Users/bahadur/PhotoManager`; `.env` there sets
  `ATELIER_PASSWORD`. Photos and outputs stay on the Mac (git-ignored).
* Deploy an update from a dev machine: `git push mac main` (the Mac checkout
  updates in place), then restart:
  `ssh bahadur@bahadurs-mac-mini "bash ~/PhotoManager/deploy/restart.sh"`.
  If `requirements.txt` changed, run `.venv/bin/pip install -r requirements.txt`
  on the Mac first.
* Start at boot (one time, asks for the Mac password):
  `ssh -t bahadur@bahadurs-mac-mini "bash ~/PhotoManager/deploy/install-service.sh"`
* Logs: `~/Library/Logs/photomanager.log`.
