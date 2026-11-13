"""End-to-end PDF CV translation pipeline."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from cv_translator.fonts import FontResolver
from cv_translator.layout import extract_page_units
from cv_translator.models import (
    PageSummary,
    TranslatableUnit,
    TranslationConfig,
    TranslationReport,
)
from cv_translator.renderer import render_page_units
from cv_translator.translator import translate_units


def _render_previews(doc: pymupdf.Document, preview_dir: Path, prefix: str, dpi: int = 130) -> list[str]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        out_path = preview_dir / f"{prefix}_page_{i + 1}.png"
        pix.save(str(out_path))
        paths.append(str(out_path))
    return paths


def translate_pdf(
    input_path: str | Path,
    output_path: str | Path,
    config: TranslationConfig,
    preview_dir: str | Path | None = None,
) -> TranslationReport:
    """Translate a PDF CV between English and French while preserving layout and styling."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(in_path))
    if len(doc) == 0:
        raise ValueError("Input PDF has zero pages.")

    before_previews: list[str] = []
    after_previews: list[str] = []
    if preview_dir is not None:
        before_previews = _render_previews(doc, Path(preview_dir), "before")

    page_units_map: list[tuple[int, list[TranslatableUnit], int]] = []
    all_units: list[TranslatableUnit] = []
    warnings: list[str] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        units, protected_count = extract_page_units(page, page_idx)
        page_units_map.append((page_idx, units, protected_count))
        all_units.extend(units)

    if not all_units:
        warnings.append(
            "No extractable text found in PDF. If this PDF is a scanned image, run OCR first."
        )

    detected_src = translate_units(all_units, config)
    if detected_src == config.target_lang:
        warnings.append(
            f"Detected source language '{detected_src}' already matches target '{config.target_lang}'; text left unchanged."
        )

    font_resolver = FontResolver(doc)
    page_summaries: list[PageSummary] = []

    for page_idx, units, protected_count in page_units_map:
        page = doc[page_idx]
        translated_count, scaled_count, fonts_used = render_page_units(
            page=page,
            page_index=page_idx,
            units=units,
            font_resolver=font_resolver,
            config=config,
        )
        page_summaries.append(
            PageSummary(
                page_index=page_idx,
                total_units=len(units),
                translated_units=translated_count,
                scaled_units=scaled_count,
                protected_spans=protected_count,
                fonts_used=fonts_used,
            )
        )
        if scaled_count > 0:
            warnings.append(
                f"Page {page_idx + 1}: slightly auto-scaled {scaled_count} text block(s) to prevent overflow/collision."
            )

    doc.save(str(out_path), deflate=True, garbage=3)
    page_count_in = len(doc)

    # Re-open saved PDF for accurate post-save preview rendering
    doc.close()
    saved_doc = pymupdf.open(str(out_path))
    page_count_out = len(saved_doc)
    if preview_dir is not None:
        after_previews = _render_previews(saved_doc, Path(preview_dir), "after")
    saved_doc.close()

    return TranslationReport(
        input_path=str(in_path),
        output_path=str(out_path),
        detected_source_lang=detected_src,
        target_lang=config.target_lang,
        backend=config.backend,
        page_count_input=page_count_in,
        page_count_output=page_count_out,
        pages=page_summaries,
        warnings=warnings,
        preview_images_before=before_previews,
        preview_images_after=after_previews,
    )
