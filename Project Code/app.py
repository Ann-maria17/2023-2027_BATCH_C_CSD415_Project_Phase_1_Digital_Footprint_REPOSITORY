"""Minimal FastAPI host for the Jinja templates. Scoring logic is unchanged."""

from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from digital_footprint.display import build_post_cards

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB
_CHUNK = 1024 * 1024

logger = logging.getLogger("digital_footprint.app")

app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


def _css_version() -> str:
    path = ROOT / "static" / "style.css"
    try:
        return str(int(path.stat().st_mtime))
    except OSError:
        return "1"


class _CssVersion:
    def __str__(self) -> str:
        return _css_version()

    def __html__(self) -> str:
        return _css_version()


templates.env.globals["css_version"] = _CssVersion()


def _error_page(request: Request, message: str, status_code: int = 400):
    return templates.TemplateResponse(
        request, "index.html", {"error": message}, status_code=status_code
    )


@app.get("/")
async def upload_page(request: Request, error: Optional[str] = None):
    return templates.TemplateResponse(request, "index.html", {"error": error})


@app.get("/score")
async def score_get():
    return RedirectResponse("/", status_code=303)


# Plain `def` so FastAPI runs it in a worker thread and the blocking
# zip/spaCy work does not freeze the event loop.
@app.post("/score")
def score_page(
    request: Request,
    export_zip: UploadFile = File(...),
    visibility: str = Form("public"),
):
    is_public = visibility != "private"
    suffix = Path(export_zip.filename or "export.zip").suffix.lower()
    if suffix != ".zip":
        return _error_page(request, "Upload a .zip of your Instagram data export.")

    try:
        from digital_footprint.config import RISK_BANDS
        from digital_footprint.extraction import extract_attributes
        from digital_footprint.ingestion import parse_export
        from digital_footprint.safe_zip import extract_whitelisted
        from digital_footprint.scoring import (
            compute_pds,
            compute_post_breakdown,
            normalise_pds,
            risk_band,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "export.zip"

            # Stream the upload to disk in chunks, enforcing a size cap.
            received = 0
            with open(zip_path, "wb") as out:
                while True:
                    chunk = export_zip.file.read(_CHUNK)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > MAX_UPLOAD_BYTES:
                        return _error_page(
                            request, "That file is too large.", status_code=413
                        )
                    out.write(chunk)

            extract_dir = tmp_path / "extracted"
            extract_dir.mkdir()
            # Only whitelisted files are written; messages/inbox are skipped.
            extract_whitelisted(zip_path, extract_dir)

            posts = parse_export(extract_dir)
            instances = extract_attributes(posts)
            pds, breakdown = compute_pds(instances, is_public=is_public)
            normalised = normalise_pds(breakdown)
            band = risk_band(normalised)
            post_rows = compute_post_breakdown(
                instances, breakdown, posts=posts
            )
            cards = build_post_cards(post_rows)
    except zipfile.BadZipFile:
        return _error_page(request, "That file is not a valid zip.")
    except FileNotFoundError:
        return _error_page(
            request,
            "This doesn't look like an Instagram HTML export "
            "(a required file is missing).",
        )
    except ValueError as exc:
        return _error_page(request, str(exc))
    except Exception:
        logger.exception("Scoring failed")
        return _error_page(request, "Could not score this export.")

    low_cut, moderate_cut = RISK_BANDS
    band_word = {"low": "Low", "moderate": "Moderate"}.get(band, "High")
    n_fix = sum(1 for card in cards if card["urgency"] == "fix_now")
    n_review = sum(1 for card in cards if card["urgency"] == "review")
    n_optional = sum(1 for card in cards if card["urgency"] == "optional")
    return templates.TemplateResponse(
        request,
        "results.html",
        {
            "normalised": normalised,
            "band": band,
            "band_word": band_word,
            "cards": cards,
            "item_count": len(post_rows),
            "n_fix": n_fix,
            "n_review": n_review,
            "n_optional": n_optional,
            "low_cut": low_cut,
            "moderate_cut": moderate_cut,
            "low_width": low_cut * 100,
            "moderate_width": (moderate_cut - low_cut) * 100,
            "high_width": (1.0 - moderate_cut) * 100,
            "marker_pct": min(100.0, max(0.0, normalised * 100.0)),
        },
    )