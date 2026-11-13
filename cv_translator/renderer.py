"""Non-destructive PDF text redaction and layout-faithful rendering."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

from cv_translator.fonts import FontResolver
from cv_translator.models import SpanStyle, TranslatableUnit, TranslationConfig

_TOKEN_RE = re.compile(r"\S+|\s+")


@dataclass
class _StyledToken:
    text: str
    font: pymupdf.Font
    base_size: float
    color: tuple[float, float, float]
    is_space: bool


def _tokenize_runs(
    page_index: int,
    runs: list[tuple[str, SpanStyle]],
    font_resolver: FontResolver,
    fonts_used: set[str],
) -> list[_StyledToken]:
    tokens: list[_StyledToken] = []
    for text, style in runs:
        if not text:
            continue
        for seg_text, font, font_label in font_resolver.split_by_glyph_coverage(page_index, style, text):
            fonts_used.add(font_label)
            for m in _TOKEN_RE.finditer(seg_text):
                part = m.group(0)
                tokens.append(
                    _StyledToken(
                        text=part,
                        font=font,
                        base_size=style.size,
                        color=style.color,
                        is_space=part.isspace(),
                    )
                )
    return tokens


def _measure_line_width(line_tokens: list[_StyledToken], scale: float) -> float:
    # Ignore trailing whitespace width for alignment and fit calculations
    trimmed = list(line_tokens)
    while trimmed and trimmed[-1].is_space:
        trimmed.pop()
    return sum(tok.font.text_length(tok.text, fontsize=tok.base_size * scale) for tok in trimmed)


def _wrap_tokens(
    tokens: list[_StyledToken],
    line0_max_w: float,
    cont_max_w: float,
    scale: float,
) -> tuple[list[list[_StyledToken]], bool]:
    """Wrap styled tokens across lines; returns (lines, any_single_token_overflow)."""
    lines: list[list[_StyledToken]] = [[]]
    cur_width = 0.0
    any_overflow = False

    def _cur_max() -> float:
        return line0_max_w if len(lines) == 1 else cont_max_w

    for tok in tokens:
        w = tok.font.text_length(tok.text, fontsize=tok.base_size * scale)
        if tok.is_space:
            if not lines[-1]:
                continue
            if cur_width + w <= _cur_max() + 0.5:
                lines[-1].append(tok)
                cur_width += w
            else:
                # Start new line instead of keeping trailing space at wrap boundary
                lines.append([])
                cur_width = 0.0
            continue

        # Trim trailing spaces temporarily when testing whether a word fits at line end
        effective_width = _measure_line_width(lines[-1], scale) if lines[-1] else 0.0
        space_tail = cur_width - effective_width
        max_w = _cur_max()

        if lines[-1] and effective_width + space_tail + w > max_w + 0.75:
            lines.append([tok])
            cur_width = w
            if w > _cur_max() + 0.75:
                any_overflow = True
        else:
            lines[-1].append(tok)
            cur_width += w
            if len(lines[-1]) == 1 and w > max_w + 0.75:
                any_overflow = True

    while len(lines) > 1 and not any(not t.is_space for t in lines[-1]):
        lines.pop()
    return lines, any_overflow


def _layout_unit(
    unit: TranslatableUnit,
    tokens: list[_StyledToken],
    config: TranslationConfig,
) -> tuple[list[list[_StyledToken]], float, float, float]:
    """Find best (wrapped_lines, scale, line_step, cont_x0) fitting available_width and available_height."""
    if not tokens:
        return [], 1.0, unit.line_height, unit.bbox[0]

    dom_size = unit.dominant_style.size
    ux0, uy0, ux1, uy1 = unit.bbox

    # Determine continuation indent (hanging indent for bullets)
    cont_x0 = unit.cont_x0
    if cont_x0 is None and unit.bullet_prefix and unit.alignment == "left":
        bullet_w = 0.0
        acc = ""
        for tok in tokens:
            acc += tok.text
            bullet_w += tok.font.text_length(tok.text, fontsize=tok.base_size)
            if len(acc) >= len(unit.bullet_prefix):
                break
        if 4.0 <= bullet_w <= 28.0:
            cont_x0 = ux0 + bullet_w
    if cont_x0 is None:
        cont_x0 = ux0

    line0_max_w = max(12.0, unit.available_width)
    indent_delta = max(0.0, cont_x0 - ux0) if unit.alignment == "left" else 0.0
    cont_max_w = max(12.0, unit.available_width - indent_delta)

    # Single-line non-wrapping check: if available_height cannot fit 2 lines, stay on 1 line and scale if needed
    single_line_only = unit.available_height < (dom_size * 0.9 + unit.line_height * 0.85)
    if len(unit.lines) == 1 and unit.alignment in ("right", "center") and single_line_only:
        single_line_only = True

    def _fits(lines: list[list[_StyledToken]], sc: float, lstep: float, overflow_word: bool) -> bool:
        if overflow_word:
            return False
        if single_line_only and len(lines) > 1:
            return False
        # Multi-line right/center headers shouldn't unexpectedly wrap if original was 1 line and tight
        total_h = (len(lines) - 1) * lstep + dom_size * sc * 0.95
        return total_h <= unit.available_height + 2.5

    # Try scale=1.0 with original line_height, then slightly tighter line_height, then downscaling font
    min_scale = config.min_font_scale if config.auto_fit else 1.0
    scale = 1.0
    while scale >= min_scale - 1e-6:
        lines, overflow_word = _wrap_tokens(tokens, line0_max_w, cont_max_w, scale)
        base_step = unit.line_height * (0.35 + 0.65 * scale)
        tight_step = min(base_step, max(dom_size * scale * 1.08, unit.line_height * 0.88 * scale))
        for candidate_step in (base_step, tight_step):
            if _fits(lines, scale, candidate_step, overflow_word):
                return lines, scale, candidate_step, cont_x0
        if not config.auto_fit:
            return lines, 1.0, base_step, cont_x0
        scale = round(scale - 0.03, 4)

    # Fallback at min_scale
    lines, _ = _wrap_tokens(tokens, line0_max_w, cont_max_w, min_scale)
    final_step = max(dom_size * min_scale * 1.06, unit.line_height * 0.88 * min_scale)
    return lines, min_scale, final_step, cont_x0


def _core_redaction_rect(bbox: tuple[float, float, float, float], origin_y: float, size: float) -> pymupdf.Rect:
    """Compute a mid-x-height redaction ribbon that clears the run without touching adjacent lines."""
    x0, y0, x1, y1 = bbox
    rx0 = x0 + 0.15 if (x1 - x0) > 1.0 else x0
    rx1 = x1 - 0.15 if (x1 - x0) > 1.0 else x1

    ry0 = max(y0, origin_y - size * 0.48)
    ry1 = min(y1, origin_y - size * 0.12)
    if ry1 - ry0 < 0.8:
        # Fallback for punctuation-only spans whose bbox sits near baseline
        h = max(0.5, y1 - y0)
        ry0 = y0 + h * 0.25
        ry1 = y1 - h * 0.25
        if ry1 <= ry0:
            ry0, ry1 = y0, y1
    return pymupdf.Rect(rx0, ry0, rx1, ry1)


def render_page_units(
    page: pymupdf.Page,
    page_index: int,
    units: list[TranslatableUnit],
    font_resolver: FontResolver,
    config: TranslationConfig,
) -> tuple[int, int, list[str]]:
    """Redact original translated units (keeping graphics/images/links) and draw translated text."""
    if not units:
        return 0, 0, []

    saved_links = page.get_links()

    # 1. Add transparent redaction boxes per translated run
    for u in units:
        for line in u.lines:
            for run in line.runs:
                rect = _core_redaction_rect(run.bbox, run.origin[1], run.style.size)
                page.add_redact_annot(rect, fill=False)

    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
    )

    # Restore any clickable links that touched redacted text
    if saved_links:
        existing = {(round(l["from"].x0, 1), round(l["from"].y0, 1), l.get("uri", "")) for l in page.get_links()}
        for lnk in saved_links:
            key = (round(lnk["from"].x0, 1), round(lnk["from"].y0, 1), lnk.get("uri", ""))
            if key not in existing:
                clean_lnk = {k: v for k, v in lnk.items() if k not in ("xref", "id")}
                try:
                    page.insert_link(clean_lnk)
                except Exception:
                    pass

    # 2. Layout and write translated runs
    scaled_count = 0
    fonts_used: set[str] = set()
    translated_count = 0

    for u in units:
        if not u.translated_runs:
            continue
        tokens = _tokenize_runs(page_index, u.translated_runs, font_resolver, fonts_used)
        if not tokens:
            continue
        lines, scale, line_step, cont_x0 = _layout_unit(u, tokens, config)
        u.scale_used = scale
        if scale < 0.99:
            scaled_count += 1
        translated_count += 1

        ux0, _uy0, ux1, _uy1 = u.bbox
        mid_x = (ux0 + ux1) / 2.0

        for line_idx, line_tokens in enumerate(lines):
            # Strip trailing whitespace tokens before drawing/measuring
            draw_tokens = list(line_tokens)
            while draw_tokens and draw_tokens[-1].is_space:
                draw_tokens.pop()
            if not draw_tokens:
                continue

            line_w = _measure_line_width(draw_tokens, scale)
            baseline_y = u.first_baseline_y + line_idx * line_step

            if u.alignment == "right":
                cursor_x = ux1 - line_w
            elif u.alignment == "center":
                cursor_x = mid_x - line_w / 2.0
            else:
                cursor_x = cont_x0 if (line_idx > 0) else ux0

            # Batch contiguous tokens sharing exact font, size, and color into single TextWriter calls
            idx = 0
            while idx < len(draw_tokens):
                tok0 = draw_tokens[idx]
                tw = pymupdf.TextWriter(page.rect)
                color = tok0.color
                j = idx
                while j < len(draw_tokens) and draw_tokens[j].color == color:
                    t = draw_tokens[j]
                    fsize = t.base_size * scale
                    buf_parts = [t.text]
                    k = j + 1
                    while (
                        k < len(draw_tokens)
                        and draw_tokens[k].color == color
                        and draw_tokens[k].font is t.font
                        and abs(draw_tokens[k].base_size - t.base_size) <= 1e-4
                    ):
                        buf_parts.append(draw_tokens[k].text)
                        k += 1
                    joined = "".join(buf_parts)
                    tw.append((cursor_x, baseline_y), joined, font=t.font, fontsize=fsize)
                    cursor_x += t.font.text_length(joined, fontsize=fsize)
                    j = k
                tw.write_text(page, color=color)
                idx = j

    return translated_count, scaled_count, sorted(fonts_used)
