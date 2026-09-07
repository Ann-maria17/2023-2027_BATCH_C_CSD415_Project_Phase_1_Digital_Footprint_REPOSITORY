"""Minimal FastAPI host for the Jinja templates. Scoring logic is unchanged."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parent
app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


def _export_root(extracted: Path) -> Path:
    direct = extracted / "your_instagram_activity"
    if direct.is_dir():
        return extracted
    for child in extracted.iterdir():
        if child.is_dir() and (child / "your_instagram_activity").is_dir():
            return child
    for found in extracted.rglob("your_instagram_activity"):
        if found.is_dir():
            return found.parent
    return extracted


@app.get("/")
async def upload_page(request: Request, error: Optional[str] = None):
    return templates.TemplateResponse(
        "index.html", {"request": request, "error": error}
    )


@app.get("/score")
async def score_get():
    return RedirectResponse("/", status_code=303)


@app.post("/score")
async def score_page(
    request: Request,
    export_zip: UploadFile = File(...),
    visibility: str = Form("public"),
):
    is_public = visibility != "private"
    suffix = Path(export_zip.filename or "export.zip").suffix.lower()
    if suffix != ".zip":
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": "Upload a .zip of your Instagram data export.",
            },
            status_code=400,
        )

    payload = await export_zip.read()
    try:
        from digital_footprint.extraction import extract_attributes
        from digital_footprint.ingestion import parse_export
        from digital_footprint.scoring import compute_pds

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "export.zip"
            zip_path.write_bytes(payload)
            extract_dir = tmp_path / "extracted"
            extract_dir.mkdir()
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(extract_dir)
            root = _export_root(extract_dir)
            posts = parse_export(root)
            instances = extract_attributes(posts)
            pds, breakdown = compute_pds(instances, is_public=is_public)
    except Exception as exc:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": f"Could not score this export: {exc}",
            },
            status_code=400,
        )

    return templates.TemplateResponse(
        "results.html",
        {
            "request": request,
            "pds": pds,
            "breakdown": breakdown,
            "is_public": is_public,
        },
    )
