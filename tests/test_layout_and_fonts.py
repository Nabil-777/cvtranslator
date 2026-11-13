"""Tests for layout analysis and font resolution."""

from __future__ import annotations

import pymupdf

from cv_translator.fonts import FontResolver, font_covers_text
from cv_translator.layout import extract_page_units, should_skip_translation
from cv_translator.models import SpanStyle


def _make_two_column_cv_pdf(tmp_path):
    pdf_path = tmp_path / "two_col_cv.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Dark left sidebar
    page.draw_rect(pymupdf.Rect(0, 0, 190, 842), fill=(0.11, 0.16, 0.28), color=None)

    f_reg = pymupdf.Font(fontfile="/usr/share/fonts/truetype/lato/Lato-Regular.ttf")
    f_bold = pymupdf.Font(fontfile="/usr/share/fonts/truetype/lato/Lato-Bold.ttf")

    def write(x, y, text, font=f_reg, size=10.5, color=(0.1, 0.1, 0.12)):
        tw = pymupdf.TextWriter(page.rect)
        tw.append((x, y), text, font=font, fontsize=size)
        tw.write_text(page, color=color)

    # Sidebar white text
    write(24, 64, "SKILLS", font=f_bold, size=12, color=(1, 1, 1))
    write(24, 86, "Python, Go, Kubernetes", size=9.5, color=(0.9, 0.94, 1))
    write(24, 110, "john@example.com", size=9.5, color=(0.9, 0.94, 1))
    write(24, 128, "2020 - 2024", size=9.5, color=(0.9, 0.94, 1))

    # Centered header in main column (x=215..565, mid=390)
    w_name = f_bold.text_length("WORK EXPERIENCE", fontsize=14)
    write(390 - w_name / 2, 64, "WORK EXPERIENCE", font=f_bold, size=14, color=(0.11, 0.16, 0.28))

    # Left job title + right-aligned date on same baseline
    write(215, 102, "Senior Network Engineer", font=f_bold, size=11)
    date_txt = "Jan 2022 - Present"
    w_date = f_reg.text_length(date_txt, fontsize=10)
    write(565 - w_date, 102, date_txt, font=f_reg, size=10, color=(0.35, 0.4, 0.5))

    # Wrapped 2-line bullet in main column
    write(215, 124, "• Designed and deployed automated BGP and OSPF backbone", size=10)
    write(224, 139, "infrastructure across 12 regional data centers in Europe.", size=10)

    doc.subset_fonts()
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_skip_non_linguistic_spans():
    assert should_skip_translation("john.doe@example.com")
    assert should_skip_translation("https://github.com/johndoe")
    assert should_skip_translation("2020 - 2024")
    assert should_skip_translation("+33 6 12 34 56 78")
    assert should_skip_translation("•")
    assert not should_skip_translation("Jan 2022 - Present")
    assert not should_skip_translation("Senior Network Engineer")


def test_layout_extracts_columns_alignments_and_wrapped_bullet(tmp_path):
    pdf_path = _make_two_column_cv_pdf(tmp_path)
    doc = pymupdf.open(str(pdf_path))
    units, protected = extract_page_units(doc[0], 0)
    doc.close()

    # Email and numeric date year range should be skipped/protected
    assert protected >= 2
    texts = [u.raw_text for u in units]
    assert not any("john@example.com" in t for t in texts)
    assert not any("2020 - 2024" in t for t in texts)

    # Left title & right date must stay separate units with proper alignments
    title_unit = next(u for u in units if "Senior Network Engineer" in u.raw_text)
    date_unit = next(u for u in units if "Jan 2022 - Present" in u.raw_text)
    assert title_unit.alignment == "left"
    assert date_unit.alignment == "right"
    # Title available_width must stop before date_unit
    assert title_unit.bbox[0] + title_unit.available_width < date_unit.bbox[0]

    # Wrapped bullet lines should merge into 1 unit with hanging indent
    bullet_unit = next(u for u in units if "Designed and deployed" in u.raw_text)
    assert len(bullet_unit.lines) == 2
    assert "data centers in Europe." in bullet_unit.raw_text
    assert bullet_unit.bullet_prefix == "• "
    assert bullet_unit.cont_x0 is not None and bullet_unit.cont_x0 > bullet_unit.bbox[0]


def test_two_column_left_aligned_heading_near_page_center_stays_left(tmp_path):
    pdf_path = tmp_path / "midpoint_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(0, 0, 195, 842), fill=(0.1, 0.15, 0.25), color=None)
    f = pymupdf.Font(fontfile="/usr/share/fonts/truetype/lato/Lato-Bold.ttf")
    tw = pymupdf.TextWriter(page.rect)
    tw.append((22, 60), "SKILLS", font=f, fontsize=11)
    # Left-aligned in right column starting at x=220 whose midpoint lands right near 297.5!
    tw.append((220, 60), "Lead Network Automation Engineer", font=f, fontsize=10.5)
    tw.append((220, 120), "Full column paragraph text spanning all the way to the right margin here.", font=f, fontsize=10)
    tw.write_text(page)
    doc.save(str(pdf_path))
    doc.close()

    doc = pymupdf.open(str(pdf_path))
    units, _ = extract_page_units(doc[0], 0)
    doc.close()
    u = next(x for x in units if "Lead Network Automation Engineer" in x.raw_text)
    assert u.alignment == "left"


def test_subsetted_font_resolves_to_unicode_metric_match(tmp_path):
    pdf_path = _make_two_column_cv_pdf(tmp_path)
    doc = pymupdf.open(str(pdf_path))
    resolver = FontResolver(doc)

    style = SpanStyle(font_name="ABCDEF+Lato-Bold", size=11.0, flags=16, color=(0.0, 0.0, 0.0))
    font, label = resolver.resolve(0, style, "Expérience professionnelle : Réseau & Sécurité")
    assert font_covers_text(font, "Expérience professionnelle : Réseau & Sécurité")
    assert "Lato" in label

    latex_style = SpanStyle(font_name="XYZABC+CMBX12", size=12.0, flags=16, color=(0.0, 0.0, 0.0))
    lm_font, lm_label = resolver.resolve(0, latex_style, "Compétences clés")
    assert font_covers_text(lm_font, "Compétences clés")
    assert "Latin Modern" in lm_label or "Termes" in lm_label or "Liberation" in lm_label
    doc.close()
