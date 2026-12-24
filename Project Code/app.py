"""Minimal FastAPI host for the Jinja templates. Scoring logic is unchanged."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from digital_footprint import hybrid, image_clues, ocr
from digital_footprint.display import build_post_cards

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB
_CHUNK = 1024 * 1024
JOB_PURGE_SECONDS = 30 * 60

logger = logging.getLogger("digital_footprint.app")

app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))

# Jobs live in memory only. Captions are never logged or written to disk.
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


class _UploadTooLarge(Exception):
    pass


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


def _read_posts(export_zip: UploadFile, tmp_path: Path):
    """Save the upload to tmp_path, read the whitelisted files, parse posts.

    Images linked from the whitelisted HTML are extracted and OCR'd before
    this returns. The temporary folder is deleted by the caller after this.
    """
    from digital_footprint.ingestion import parse_export
    from digital_footprint.safe_zip import extract_whitelisted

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
                raise _UploadTooLarge()
            out.write(chunk)

    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    # Only whitelisted files are written; messages/inbox are skipped.
    extract_whitelisted(zip_path, extract_dir)
    posts = parse_export(extract_dir)

    # Extract only images linked from the whitelisted HTML, then OCR them.
    refs: list[str] = []
    for post in posts:
        for ref in post.get("image_refs") or []:
            if ref not in refs:
                refs.append(ref)
    if refs:
        extract_whitelisted(zip_path, extract_dir, extra_files=refs)
        root = extract_dir.resolve()

        def path_for_ref(ref: str) -> Path | None:
            path = (extract_dir / ref).resolve()
            try:
                path.relative_to(root)
            except ValueError:
                return None
            return path

        ocr.attach_ocr_text(posts, path_for_ref)
        # Run CLIP on the same images, before the temporary folder is deleted.
        image_clues.attach_image_clues(posts, path_for_ref)
    return posts


def _build_results_context(posts, instances, is_public: bool, method_used: str) -> dict:
    from digital_footprint.config import RISK_BANDS
    from digital_footprint.scoring import (
        compute_pds,
        compute_post_breakdown,
        normalise_pds,
        risk_band,
    )

    pds, breakdown = compute_pds(instances, is_public=is_public)
    normalised = normalise_pds(breakdown)
    band = risk_band(normalised)
    post_rows = compute_post_breakdown(instances, breakdown, posts=posts)
    cards = build_post_cards(post_rows)

    low_cut, moderate_cut = RISK_BANDS
    band_word = {"low": "Low", "moderate": "Moderate"}.get(band, "High")
    n_fix = sum(1 for card in cards if card["urgency"] == "fix_now")
    n_review = sum(1 for card in cards if card["urgency"] == "review")
    n_optional = sum(1 for card in cards if card["urgency"] == "optional")
    return {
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
        "method_used": method_used,
    }


def _purge_jobs() -> None:
    now = time.monotonic()
    with _JOBS_LOCK:
        stale = [
            job_id
            for job_id, job in _JOBS.items()
            if now - job["created"] > JOB_PURGE_SECONDS
        ]
        for job_id in stale:
            _JOBS.pop(job_id, None)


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
        from digital_footprint.extraction import extract_attributes

        with tempfile.TemporaryDirectory() as tmp:
            posts = _read_posts(export_zip, Path(tmp))
        instances = extract_attributes(posts)
        context = _build_results_context(posts, instances, is_public, "rules")
    except _UploadTooLarge:
        return _error_page(
            request, "That file is too large.", status_code=413
        )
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

    return templates.TemplateResponse(request, "results.html", context)


@app.post("/scan")
def scan_start(
    export_zip: UploadFile = File(...),
    visibility: str = Form("public"),
):
    is_public = visibility != "private"
    suffix = Path(export_zip.filename or "export.zip").suffix.lower()
    if suffix != ".zip":
        return JSONResponse(
            {"error": "Upload a .zip of your Instagram data export."},
            status_code=400,
        )

    try:
        with tempfile.TemporaryDirectory() as tmp:
            posts = _read_posts(export_zip, Path(tmp))
    except _UploadTooLarge:
        return JSONResponse(
            {"error": "That file is too large."}, status_code=413
        )
    except zipfile.BadZipFile:
        return JSONResponse(
            {"error": "That file is not a valid zip."}, status_code=400
        )
    except FileNotFoundError:
        return JSONResponse(
            {
                "error": "This doesn't look like an Instagram HTML export "
                "(a required file is missing)."
            },
            status_code=400,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        logger.exception("Reading export failed")
        return JSONResponse(
            {"error": "Could not score this export."}, status_code=400
        )

    _purge_jobs()
    job_id = uuid.uuid4().hex
    job = {
        "done": 0,
        "total": len(posts),
        "finished": False,
        "error": None,
        "context": None,
        "created": time.monotonic(),
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    def run() -> None:
        def progress(done: int, total: int) -> None:
            with _JOBS_LOCK:
                job["done"] = done
                job["total"] = total

        try:
            instances, method_used = hybrid.run_hybrid(posts, progress)
            context = _build_results_context(
                posts, instances, is_public, method_used
            )
            with _JOBS_LOCK:
                job["context"] = context
                job["finished"] = True
        except Exception:
            logger.exception("Hybrid scan failed")
            with _JOBS_LOCK:
                job["error"] = "Could not score this export."
                job["finished"] = True

    threading.Thread(target=run, daemon=True).start()
    return JSONResponse({"job_id": job_id})


@app.get("/progress/{job_id}")
def scan_progress(job_id: str):
    _purge_jobs()
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return JSONResponse({"error": "Unknown job."}, status_code=404)
        return {
            "done": job["done"],
            "total": job["total"],
            "finished": job["finished"],
            "error": job["error"],
        }


@app.get("/results/{job_id}")
def scan_results(request: Request, job_id: str):
    _purge_jobs()
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None or not job["finished"]:
            return RedirectResponse("/", status_code=303)
        _JOBS.pop(job_id, None)
        context = job["context"]
        error = job["error"]
    if error:
        return _error_page(request, error)
    return templates.TemplateResponse(request, "results.html", context)
