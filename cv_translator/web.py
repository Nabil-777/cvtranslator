"""FastAPI web interface for layout-preserving EN <-> FR PDF CV translation."""

from __future__ import annotations

import re
import tempfile
import uuid
from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from cv_translator.models import TranslationConfig
from cv_translator.pipeline import translate_pdf
from cv_translator.translator import detect_language

app = FastAPI(title="CV Studio — Format-Preserving EN <-> FR Translator")

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_JOBS_ROOT = Path(tempfile.gettempdir()) / "cv_translator_jobs"
_JOBS_ROOT.mkdir(parents=True, exist_ok=True)
_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")


def _validate_pdf_upload(file: UploadFile, raw_bytes: bytes) -> str:
    filename = Path(file.filename or "cv.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return filename


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not _STATIC_INDEX.is_file():
        raise HTTPException(status_code=500, detail="Frontend template missing.")
    return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/inspect")
async def api_inspect(file: UploadFile = File(...)) -> JSONResponse:
    """Quickly inspect uploaded PDF: page count, detected language, fonts, and page previews."""
    raw_bytes = await file.read()
    _validate_pdf_upload(file, raw_bytes)

    job_id = uuid.uuid4().hex[:12]
    job_dir = _JOBS_ROOT / job_id
    preview_dir = job_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    in_path = job_dir / "inspect.pdf"
    in_path.write_bytes(raw_bytes)

    try:
        doc = pymupdf.open(str(in_path))
        if len(doc) == 0:
            doc.close()
            raise ValueError("PDF has zero pages.")
        sample_text = "\n".join(page.get_text("text") for page in doc)
        fonts: list[str] = []
        seen_fonts: set[str] = set()
        previews: list[str] = []
        for idx, page in enumerate(doc):
            for f_info in page.get_fonts(full=True):
                raw_name = (f_info[3] or "").strip()
                clean_name = _SUBSET_PREFIX_RE.sub("", raw_name)
                if clean_name and clean_name not in seen_fonts:
                    seen_fonts.add(clean_name)
                    fonts.append(clean_name)
            pix = page.get_pixmap(dpi=120, alpha=False)
            img_name = f"inspect_page_{idx + 1}.png"
            pix.save(str(preview_dir / img_name))
            previews.append(f"/api/jobs/{job_id}/preview/{img_name}")
        page_count = len(doc)
        doc.close()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc

    return JSONResponse(
        {
            "job_id": job_id,
            "page_count": page_count,
            "detected_lang": detect_language(sample_text),
            "fonts": fonts,
            "previews": previews,
        }
    )


@app.post("/api/translate")
async def api_translate(
    file: UploadFile = File(...),
    direction: str = Form("auto"),
    backend: str = Form("google_free"),
    preserve_terms: str = Form(""),
    preserve_tech_keywords: str = Form("true"),
    api_key: str = Form(""),
    model: str = Form(""),
    base_url: str = Form(""),
    auto_fit: str = Form("true"),
) -> JSONResponse:
    raw_bytes = await file.read()
    filename = _validate_pdf_upload(file, raw_bytes)

    job_id = uuid.uuid4().hex[:12]
    job_dir = _JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    in_path = job_dir / "input.pdf"
    in_path.write_bytes(raw_bytes)

    try:
        doc = pymupdf.open(str(in_path))
        sample_text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc

    if direction == "en-fr":
        src_lang, tgt_lang = "en", "fr"
    elif direction == "fr-en":
        src_lang, tgt_lang = "fr", "en"
    else:
        detected = detect_language(sample_text)
        src_lang = detected
        tgt_lang = "fr" if detected == "en" else "en"

    stem = Path(filename).stem
    out_filename = f"{stem}_{tgt_lang}.pdf"
    out_path = job_dir / out_filename
    preview_dir = job_dir / "previews"

    terms = [t.strip() for t in preserve_terms.split(",") if t.strip()]
    config = TranslationConfig(
        source_lang=src_lang,  # type: ignore[arg-type]
        target_lang=tgt_lang,  # type: ignore[arg-type]
        backend=backend,  # type: ignore[arg-type]
        api_key=api_key.strip() or None,
        base_url=base_url.strip() or None,
        model=model.strip() or None,
        preserve_terms=terms,
        preserve_tech_keywords=preserve_tech_keywords.lower() == "true",
        auto_fit=auto_fit.lower() == "true",
    )

    try:
        report = translate_pdf(in_path, out_path, config, preview_dir=preview_dir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    previews = [
        {
            "before": f"/api/jobs/{job_id}/preview/{Path(before_p).name}",
            "after": f"/api/jobs/{job_id}/preview/{Path(after_p).name}",
        }
        for before_p, after_p in zip(report.preview_images_before, report.preview_images_after)
    ]

    return JSONResponse(
        {
            "job_id": job_id,
            "detected_source_lang": report.detected_source_lang,
            "target_lang": report.target_lang,
            "backend": report.backend,
            "page_count_input": report.page_count_input,
            "page_count_output": report.page_count_output,
            "output_filename": out_filename,
            "download_url": f"/api/jobs/{job_id}/download/{out_filename}",
            "warnings": report.warnings,
            "pages": [
                {
                    "page_index": p.page_index,
                    "total_units": p.total_units,
                    "translated_units": p.translated_units,
                    "scaled_units": p.scaled_units,
                    "protected_spans": p.protected_spans,
                    "fonts_used": p.fonts_used,
                }
                for p in report.pages
            ],
            "previews": previews,
        }
    )


def _validate_job_dir(job_id: str) -> Path:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    job_dir = _JOBS_ROOT / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail="Job not found.")
    return job_dir


@app.get("/api/jobs/{job_id}/preview/{image_name}")
def get_preview(job_id: str, image_name: str) -> FileResponse:
    job_dir = _validate_job_dir(job_id)
    safe_name = Path(image_name).name
    path = job_dir / "previews" / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Preview image not found.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/jobs/{job_id}/download/{filename}")
def download_result(job_id: str, filename: str) -> FileResponse:
    job_dir = _validate_job_dir(job_id)
    safe_name = Path(filename).name
    path = job_dir / safe_name
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="Translated PDF not found.")
    return FileResponse(str(path), media_type="application/pdf", filename=safe_name)
