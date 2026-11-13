"""Tests for the FastAPI web server endpoints."""

from __future__ import annotations

import pymupdf
from fastapi.testclient import TestClient

from cv_translator.web import app


def _sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page()
    tw = pymupdf.TextWriter(p.rect)
    tw.append((60, 80), "WORK EXPERIENCE", fontsize=14)
    tw.append((60, 105), "Senior Software Engineer", fontsize=11)
    tw.write_text(p)
    return doc.tobytes()


def test_web_health_and_index():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/")
    assert r.status_code == 200
    assert "CV Studio" in r.text
    assert "/api/inspect" in r.text


def test_web_inspect_pdf():
    client = TestClient(app)
    pdf_bytes = _sample_pdf_bytes()
    resp = client.post(
        "/api/inspect",
        files={"file": ("my_resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["page_count"] == 1
    assert data["detected_lang"] == "en"
    assert len(data["previews"]) == 1
    prev = client.get(data["previews"][0])
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/png"


def test_web_translate_and_download():
    client = TestClient(app)
    pdf_bytes = _sample_pdf_bytes()
    resp = client.post(
        "/api/translate",
        files={"file": ("my_resume.pdf", pdf_bytes, "application/pdf")},
        data={"direction": "en-fr", "backend": "mock", "auto_fit": "true"},
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["detected_source_lang"] == "en"
    assert payload["target_lang"] == "fr"
    assert payload["page_count_output"] == 1
    assert len(payload["previews"]) == 1

    dl = client.get(payload["download_url"])
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/pdf"
    out_doc = pymupdf.open("pdf", dl.content)
    assert "Expérience professionnelle" in out_doc[0].get_text().replace("\xa0", " ")
    out_doc.close()

    prev = client.get(payload["previews"][0]["after"])
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/png"


def test_web_rejects_non_pdf():
    client = TestClient(app)
    resp = client.post(
        "/api/translate",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
