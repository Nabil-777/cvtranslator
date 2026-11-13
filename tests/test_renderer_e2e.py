"""End-to-end PDF translation tests verifying layout, graphics, links, fonts, and page count."""

from __future__ import annotations

import shutil
import subprocess

import pymupdf
import pytest

from cv_translator.models import TranslationConfig
from cv_translator.pipeline import translate_pdf


def _build_modern_cv(path):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Sidebar background & header rule
    page.draw_rect(pymupdf.Rect(0, 0, 195, 842), fill=(0.10, 0.17, 0.30), color=None)
    page.draw_line((220, 105), (565, 105), color=(0.20, 0.45, 0.85), width=1.5)

    f_reg = pymupdf.Font(fontfile="/usr/share/fonts/truetype/lato/Lato-Regular.ttf")
    f_bold = pymupdf.Font(fontfile="/usr/share/fonts/truetype/lato/Lato-Bold.ttf")

    def draw(x, y, text, font=f_reg, size=10.0, color=(0.12, 0.14, 0.18)):
        tw = pymupdf.TextWriter(page.rect)
        tw.append((x, y), text, font=font, fontsize=size)
        tw.write_text(page, color=color)

    # Sidebar
    draw(24, 65, "SKILLS", f_bold, 12.0, (1.0, 1.0, 1.0))
    draw(24, 90, "Python, BGP, Kubernetes", f_reg, 9.5, (0.88, 0.92, 0.98))
    draw(24, 125, "LANGUAGES", f_bold, 12.0, (1.0, 1.0, 1.0))
    draw(24, 148, "English: Native", f_reg, 9.5, (0.88, 0.92, 0.98))
    draw(24, 165, "French: Fluent", f_reg, 9.5, (0.88, 0.92, 0.98))
    draw(24, 200, "https://github.com/alex", f_reg, 9.0, (0.65, 0.82, 1.0))

    # Main header (centered around x=392.5)
    title = "Senior Network Engineer"
    tw_w = f_bold.text_length(title, fontsize=16)
    draw(392.5 - tw_w / 2, 66, title, f_bold, 16.0, (0.10, 0.17, 0.30))

    # Clickable link over GitHub text
    page.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(22, 188, 175, 205),
            "uri": "https://github.com/alex",
        }
    )

    # Section heading + left/right job row
    draw(220, 130, "WORK EXPERIENCE", f_bold, 12.0, (0.20, 0.45, 0.85))
    draw(220, 155, "Network Engineer", f_bold, 10.5)
    dt = "2021 - Present"
    draw(565 - f_reg.text_length(dt, fontsize=9.5), 155, dt, f_reg, 9.5, (0.4, 0.45, 0.55))

    # Inline bold run inside bullet
    tw = pymupdf.TextWriter(page.rect)
    cx = 220.0
    for txt, fnt in [("• Built ", f_reg), ("automated", f_bold), (" network tools for cloud.", f_reg)]:
        tw.append((cx, 176), txt, font=fnt, fontsize=10.0)
        cx += fnt.text_length(txt, fontsize=10.0)
    tw.write_text(page, color=(0.12, 0.14, 0.18))

    doc.subset_fonts()
    doc.save(str(path))
    doc.close()


def test_e2e_modern_cv_preserves_graphics_links_colors_and_page_count(tmp_path):
    in_pdf = tmp_path / "modern_cv.pdf"
    out_pdf = tmp_path / "modern_cv_fr.pdf"
    previews = tmp_path / "previews"
    _build_modern_cv(in_pdf)

    before_doc = pymupdf.open(str(in_pdf))
    before_drawings = len(before_doc[0].get_drawings())
    before_rect = before_doc[0].rect
    before_doc.close()

    report = translate_pdf(
        in_pdf,
        out_pdf,
        TranslationConfig(source_lang="auto", target_lang="fr", backend="mock"),
        preview_dir=previews,
    )

    assert report.detected_source_lang == "en"
    assert report.page_count_input == 1
    assert report.page_count_output == 1
    assert len(report.preview_images_before) == 1
    assert len(report.preview_images_after) == 1

    after_doc = pymupdf.open(str(out_pdf))
    page = after_doc[0]
    assert page.rect == before_rect
    assert len(page.get_drawings()) == before_drawings
    assert any(l.get("uri") == "https://github.com/alex" for l in page.get_links())

    full_text = page.get_text("text").replace("\xa0", " ").replace("\u2010", "-")
    assert "Expérience professionnelle" in full_text
    assert "Compétences" in full_text
    assert "Présent" in full_text
    assert "https://github.com/alex" in full_text
    assert "• Créé automated réseau" in full_text

    # Verify white color preserved on sidebar text and bold preserved on inline highlight
    raw = page.get_text("dict")
    all_spans = [
        s
        for b in raw["blocks"]
        for l in b.get("lines", [])
        for s in l.get("spans", [])
    ]
    sidebar_spans = [s for s in all_spans if s["bbox"][0] < 190 and "Compétences" in s["text"]]
    assert sidebar_spans and sidebar_spans[0]["color"] == 0xFFFFFF
    bold_spans = [s for s in all_spans if "automated" in s["text"]]
    assert bold_spans and ("bold" in bold_spans[0]["font"].lower() or (bold_spans[0]["flags"] & 16))
    after_doc.close()


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_e2e_pdflatex_cv_subsetted_fonts(tmp_path):
    tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.8in]{geometry}
\begin{document}
\begin{center}
{\Large\bfseries Alex Martin}\\
Senior Network Engineer
\end{center}
\section*{Work Experience}
\textbf{Network Engineer} \hfill 2021 -- Present\\
Designed and built automated network tools for enterprise systems.
\section*{Skills}
Python, Linux, BGP, OSPF
\end{document}
"""
    tex_path = tmp_path / "latex_cv.tex"
    tex_path.write_text(tex)
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(tmp_path), str(tex_path)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    in_pdf = tmp_path / "latex_cv.pdf"
    out_pdf = tmp_path / "latex_cv_fr.pdf"

    report = translate_pdf(
        in_pdf,
        out_pdf,
        TranslationConfig(source_lang="en", target_lang="fr", backend="mock", preserve_terms=["Alex Martin"]),
    )
    assert report.page_count_output == 1
    out_doc = pymupdf.open(str(out_pdf))
    txt = out_doc[0].get_text("text").replace("\xa0", " ").replace("\u2010", "-")
    assert "Alex Martin" in txt
    assert "Expérience professionnelle" in txt
    assert "Ingénieur réseau senior" in txt
    assert "Présent" in txt
    out_doc.close()
