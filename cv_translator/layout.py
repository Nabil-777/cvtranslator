"""PDF page layout analysis: span extraction, column detection, grouping, and collision bounds."""

from __future__ import annotations

import re
from statistics import median

import pymupdf

from cv_translator.models import (
    Alignment,
    LineSegment,
    SpanStyle,
    StyledRun,
    TranslatableUnit,
)

_ICON_FONT_RE = re.compile(
    r"(fontawesome|font\s*awesome|wingdings|webdings|zapfdingbats|dingbats|symbol|"
    r"material|icomoon|octicons|ionicons|devicons|feather|lucide|glyphicons)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
_URL_RE = re.compile(r"^(?:https?://|www\.|linkedin\.com/|github\.com/|gitlab\.com/|bit\.ly/|t\.co/)[^\s]+$", re.IGNORECASE)
_HANDLE_RE = re.compile(r"^@[A-Za-z0-9_.-]+$")
_BULLET_PREFIX_RE = re.compile(r"^([•◦▪▫▸▹►❖✓✔●○■□◆◇➤➔→\-\*]\s+|(?:\d{1,2}[.)]\s+))")
_STANDALONE_BULLET_RE = re.compile(r"^[•◦▪▫▸▹►❖✓✔★☆●○■□◆◇➤➔→\-\*|/—–·]+$")


def _normalize_pdf_text(text: str) -> str:
    """Normalize PDF non-breaking/thin spaces and Unicode hyphens to standard ASCII space/hyphen."""
    return (
        text.replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\u2007", " ")
        .replace("\u2009", " ")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
    )


def _int_to_rgb(color_int: int) -> tuple[float, float, float]:
    r = ((color_int >> 16) & 0xFF) / 255.0
    g = ((color_int >> 8) & 0xFF) / 255.0
    b = (color_int & 0xFF) / 255.0
    return (r, g, b)


def is_icon_or_pua_span(font_name: str, text: str) -> bool:
    """Return True if a span is an icon font or Private Use Area glyph that must stay untouched."""
    stripped = text.strip()
    if not stripped:
        return True
    if _ICON_FONT_RE.search(font_name):
        return True
    # Private Use Area glyphs (FontAwesome, Nerd Fonts, Material icons, etc.)
    if all(
        ch.isspace() or (0xE000 <= ord(ch) <= 0xF8FF) or ord(ch) >= 0xF0000
        for ch in stripped
    ):
        return True
    return False


def is_standalone_bullet(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and bool(_STANDALONE_BULLET_RE.match(stripped))


def should_skip_translation(text: str) -> bool:
    """Return True for text that carries no natural-language words (emails, URLs, numeric dates, symbols)."""
    stripped = text.strip()
    if not stripped:
        return True
    if _STANDALONE_BULLET_RE.match(stripped):
        return True

    # Check if every whitespace/pipe-delimited token is non-linguistic (URL, email, phone, digits)
    tokens = [t.strip("•|,;/()[]") for t in stripped.split() if t.strip("•|,;/()[]")]
    if not tokens:
        return True

    has_alphabetic_word = False
    for tok in tokens:
        if _EMAIL_RE.match(tok) or _URL_RE.match(tok) or _HANDLE_RE.match(tok):
            continue
        # Remove common phone/numeric punctuation
        core = re.sub(r"[0-9+\-./:%(),–—$€£¥#]", "", tok)
        if any(c.isalpha() for c in core):
            # Ignore single-letter codes / units unless they're real words or accented
            if len(core) >= 2 or any(ord(c) > 127 for c in core) or core.lower() in {"a", "i", "à", "y"}:
                has_alphabetic_word = True
                break
    return not has_alphabetic_word


def _styles_match(a: SpanStyle, b: SpanStyle) -> bool:
    return (
        a.font_name == b.font_name
        and abs(a.size - b.size) <= 0.15
        and a.flags == b.flags
        and tuple(round(c, 2) for c in a.color) == tuple(round(c, 2) for c in b.color)
    )


def _merge_adjacent_runs(runs: list[StyledRun]) -> list[StyledRun]:
    if not runs:
        return []
    merged: list[StyledRun] = [runs[0]]
    for nxt in runs[1:]:
        prev = merged[-1]
        gap = nxt.bbox[0] - prev.bbox[2]
        min_size = min(prev.style.size, nxt.style.size)
        needs_space = (
            gap > min_size * 0.16
            and prev.text
            and nxt.text
            and not prev.text[-1].isspace()
            and not nxt.text[0].isspace()
        )
        if _styles_match(prev.style, nxt.style):
            sep = " " if needs_space else ""
            merged[-1] = StyledRun(
                text=prev.text + sep + nxt.text,
                style=prev.style,
                bbox=(
                    min(prev.bbox[0], nxt.bbox[0]),
                    min(prev.bbox[1], nxt.bbox[1]),
                    max(prev.bbox[2], nxt.bbox[2]),
                    max(prev.bbox[3], nxt.bbox[3]),
                ),
                origin=prev.origin,
            )
        else:
            if needs_space:
                merged[-1] = StyledRun(
                    text=prev.text + " ",
                    style=prev.style,
                    bbox=prev.bbox,
                    origin=prev.origin,
                )
            merged.append(nxt)
    return merged


def _split_line_into_segments(
    raw_line: dict,
    protected_counter: list[int],
) -> tuple[list[LineSegment], list[tuple[float, float, float, float]]]:
    """Split one PyMuPDF dict line into horizontally contiguous segments, keeping icon/bullet glyphs intact."""
    direction = raw_line.get("dir", (1.0, 0.0))
    is_horizontal = abs(direction[0] - 1.0) <= 0.1 and abs(direction[1]) <= 0.1

    spans = sorted(raw_line.get("spans", []), key=lambda s: s["bbox"][0])
    if not spans:
        return [], []

    # Collect protected boxes (icons, standalone bullets, rotated text) so we don't redact them
    active_runs: list[StyledRun] = []
    anchor_bullets: list[tuple[float, float, float, float]] = []

    for sp in spans:
        txt = _normalize_pdf_text(sp.get("text", ""))
        if not txt or not txt.strip():
            continue
        bbox = tuple(float(v) for v in sp["bbox"])
        origin = tuple(float(v) for v in sp["origin"])
        if not is_horizontal or is_icon_or_pua_span(sp.get("font", ""), txt):
            protected_counter[0] += 1
            anchor_bullets.append(bbox)
            continue
        if is_standalone_bullet(txt):
            protected_counter[0] += 1
            anchor_bullets.append(bbox)
            continue

        style = SpanStyle(
            font_name=sp.get("font", "Helvetica"),
            size=float(sp.get("size", 10.0)),
            flags=int(sp.get("flags", 0)),
            color=_int_to_rgb(int(sp.get("color", 0))),
        )
        active_runs.append(StyledRun(text=txt, style=style, bbox=bbox, origin=origin))

    if not active_runs:
        return [], anchor_bullets

    groups: list[list[StyledRun]] = [[active_runs[0]]]
    for run in active_runs[1:]:
        prev = groups[-1][-1]
        gap = run.bbox[0] - prev.bbox[2]
        split_threshold = max(prev.style.size * 1.75, run.style.size * 1.75, 16.0)
        if gap > split_threshold:
            groups.append([run])
        else:
            groups[-1].append(run)

    segments: list[LineSegment] = []
    for grp in groups:
        merged_runs = _merge_adjacent_runs(grp)
        full_text = "".join(r.text for r in merged_runs).strip()
        if not full_text:
            continue
        x0 = min(r.bbox[0] for r in merged_runs)
        y0 = min(r.bbox[1] for r in merged_runs)
        x1 = max(r.bbox[2] for r in merged_runs)
        y1 = max(r.bbox[3] for r in merged_runs)
        origin_y = float(median([r.origin[1] for r in merged_runs]))

        bullet_prefix = ""
        m = _BULLET_PREFIX_RE.match(full_text)
        if m:
            bullet_prefix = m.group(1)

        skip = should_skip_translation(full_text)
        if skip:
            protected_counter[0] += len(merged_runs)

        segments.append(
            LineSegment(
                runs=merged_runs,
                bbox=(x0, y0, x1, y1),
                origin_y=origin_y,
                bullet_prefix=bullet_prefix,
                text_x0=x0,
                skip_translation=skip,
            )
        )

    return segments, anchor_bullets


def _detect_column_ranges(segments: list[LineSegment], page_width: float) -> list[tuple[float, float]]:
    """Find major vertical column x-ranges separated by clear full-height gutters."""
    if not segments:
        return [(0.0, page_width)]

    # Build horizontal coverage intervals on a 1pt grid across the page
    w = max(1, int(page_width) + 1)
    coverage = [0] * w
    for seg in segments:
        # Ignore very wide header/banner spans (> 65% of page width) when finding sidebar gutters
        if (seg.bbox[2] - seg.bbox[0]) > page_width * 0.65:
            continue
        x0 = max(0, int(seg.bbox[0]))
        x1 = min(w - 1, int(seg.bbox[2]))
        for x in range(x0, x1 + 1):
            coverage[x] += 1

    content_min = min(seg.bbox[0] for seg in segments)
    content_max = max(seg.bbox[2] for seg in segments)
    # Look for interior empty bands >= 14pt wide between 15% and 85% of page width
    gutters: list[tuple[float, float]] = []
    in_gap = False
    gap_start = 0
    for x in range(int(page_width * 0.15), int(page_width * 0.85)):
        if coverage[x] == 0:
            if not in_gap:
                in_gap = True
                gap_start = x
        else:
            if in_gap:
                if x - gap_start >= 14:
                    gutters.append((float(gap_start), float(x)))
                in_gap = False

    if not gutters:
        return [(max(0.0, content_min), min(page_width, content_max))]

    cols: list[tuple[float, float]] = []
    cur_left = max(0.0, content_min)
    for g0, g1 in gutters:
        if g0 - cur_left >= 40.0:
            cols.append((cur_left, g0))
            cur_left = g1
    if content_max - cur_left >= 40.0:
        cols.append((cur_left, content_max))
    return cols or [(max(0.0, content_min), min(page_width, content_max))]


def _find_column(seg: LineSegment, cols: list[tuple[float, float]]) -> tuple[float, float]:
    # Wide spans crossing multiple columns get full content span
    seg_w = seg.bbox[2] - seg.bbox[0]
    overlapping = [c for c in cols if min(seg.bbox[2], c[1]) - max(seg.bbox[0], c[0]) > 4.0]
    if len(overlapping) == 1:
        return overlapping[0]
    if len(overlapping) > 1:
        return (overlapping[0][0], overlapping[-1][1])
    # Nearest column fallback
    mid = (seg.bbox[0] + seg.bbox[2]) / 2.0
    return min(cols, key=lambda c: abs(mid - (c[0] + c[1]) / 2.0))


def _assign_alignments(segments: list[LineSegment], cols: list[tuple[float, float]], page_width: float) -> None:
    """Determine left/center/right alignment for each LineSegment."""
    # Group into visual rows to identify left-title / right-date pairs inside a column
    sorted_segs = sorted(segments, key=lambda s: (round(s.origin_y, 1), s.bbox[0]))
    row_peers: dict[int, list[LineSegment]] = {}
    for seg in sorted_segs:
        key = round(seg.origin_y / 3.0)
        row_peers.setdefault(key, []).append(seg)

    # Identify shared right-edges (x1 aligned within 3pt across multiple segments)
    right_edge_counts: dict[int, int] = {}
    for seg in segments:
        col = _find_column(seg, cols)
        if seg.bbox[0] > (col[0] + col[1]) * 0.45:
            bucket = round(seg.bbox[2] / 3.0)
            right_edge_counts[bucket] = right_edge_counts.get(bucket, 0) + 1

    for seg in segments:
        col = _find_column(seg, cols)
        col_w = max(1.0, col[1] - col[0])
        seg_mid = (seg.bbox[0] + seg.bbox[2]) / 2.0
        col_mid = (col[0] + col[1]) / 2.0
        page_mid = page_width / 2.0

        peers = [
            p
            for p in row_peers.get(round(seg.origin_y / 3.0), [])
            if p is not seg and _find_column(p, cols) == col
        ]
        has_left_peer = any(p.bbox[2] < seg.bbox[0] - 12.0 for p in peers)

        right_bucket = round(seg.bbox[2] / 3.0)
        near_col_right = abs(seg.bbox[2] - col[1]) <= 12.0 and (seg.bbox[0] - col[0]) > col_w * 0.45
        shares_right_edge = right_edge_counts.get(right_bucket, 0) >= 2 and (seg.bbox[0] - col[0]) > col_w * 0.48

        if (has_left_peer and seg.bbox[0] > col_mid - 15.0) or near_col_right or shares_right_edge:
            seg.alignment = "right"
        elif (seg.bbox[0] - col[0]) > 18.0 and (col[1] - seg.bbox[2]) > 18.0 and (
            abs(seg_mid - col_mid) <= 8.0
            or (len(cols) == 1 and abs(seg_mid - page_mid) <= 8.0)
        ):
            seg.alignment = "center"
        else:
            seg.alignment = "left"


def _can_merge_lines(
    prev: LineSegment,
    curr: LineSegment,
    col: tuple[float, float],
    anchor_bullets: list[tuple[float, float, float, float]],
) -> tuple[bool, float | None]:
    """Decide whether `curr` is a wrapped continuation line of `prev`. Returns (merge, hanging_x0)."""
    if prev.skip_translation or curr.skip_translation:
        return False, None
    if prev.alignment != curr.alignment:
        return False, None
    if prev.alignment == "right":
        return False, None

    # Do not start merging if curr itself begins a new bullet/numbered item
    if curr.bullet_prefix:
        return False, None
    # Also check if a standalone protected bullet sits right to the left of curr
    for bx0, by0, bx1, by1 in anchor_bullets:
        if abs((by0 + by1) / 2.0 - (curr.bbox[1] + curr.bbox[3]) / 2.0) <= 6.0 and 0 <= curr.bbox[0] - bx1 <= 18.0:
            return False, None

    max_size = max(prev.dominant_style.size, curr.dominant_style.size)
    if abs(prev.dominant_style.size - curr.dominant_style.size) > 0.9:
        return False, None

    # Line spacing check
    dy_base = curr.origin_y - prev.origin_y
    v_gap = curr.bbox[1] - prev.bbox[3]
    if dy_base <= 0 or dy_base > max_size * 1.75 or v_gap > max_size * 0.85:
        return False, None

    # Compare tail style of prev with head style of curr (allows "Label: long body..." wrapping onto regular line)
    prev_tail_style = prev.runs[-1].style
    curr_head_style = curr.runs[0].style
    if (
        prev_tail_style.is_bold != curr_head_style.is_bold
        and prev_tail_style.is_italic != curr_head_style.is_italic
    ):
        # Allow if prev has bold label + regular body, else separate heading from body
        if len(prev.runs) == 1:
            return False, None
    elif prev_tail_style.is_bold != curr_head_style.is_bold and len(prev.runs) == 1:
        return False, None

    if prev.alignment == "center":
        col_w = col[1] - col[0]
        if (prev.bbox[2] - prev.bbox[0]) >= col_w * 0.65:
            return True, None
        return False, None

    # Horizontal indent compatibility
    dx = curr.bbox[0] - prev.bbox[0]
    hanging_x0: float | None = None
    if abs(dx) <= 4.5:
        indent_ok = True
    elif prev.bullet_prefix and 4.5 < dx <= 30.0:
        indent_ok = True
        hanging_x0 = curr.bbox[0]
    else:
        indent_ok = False

    if not indent_ok:
        return False, None

    # Only merge if prev looks like a wrapped line (fills substantial column width OR clearly mid-sentence)
    col_right = col[1]
    avail_line_w = max(1.0, col_right - prev.bbox[0])
    prev_fill_ratio = (prev.bbox[2] - prev.bbox[0]) / avail_line_w
    prev_text = prev.text.strip()
    curr_text = curr.text.strip()
    ends_mid_sentence = (
        prev_text.endswith((",", "-", "–", "(", "/"))
        or (not prev_text.endswith((".", "!", "?", ":")) and curr_text[:1].islower())
    )

    if prev_fill_ratio >= 0.72 or ends_mid_sentence:
        return True, hanging_x0
    return False, None


def _compute_available_bounds(
    units: list[TranslatableUnit],
    all_segments: list[LineSegment],
    anchor_bullets: list[tuple[float, float, float, float]],
    drawings: list[dict],
    cols: list[tuple[float, float]],
    page_rect: pymupdf.Rect,
) -> None:
    """Compute non-overlapping available_width and available_height for each unit."""
    page_w = float(page_rect.width)
    page_h = float(page_rect.height)

    # Collect rigid obstacles (other segments, protected bullets/icons, horizontal divider lines)
    obstacles: list[tuple[float, float, float, float]] = [s.bbox for s in all_segments] + list(anchor_bullets)
    rule_lines: list[tuple[float, float, float]] = []  # (y, x0, x1)
    enclosing_boxes: list[tuple[float, float, float, float]] = []
    panel_rects: list[tuple[float, float, float, float]] = []

    for d in drawings:
        rect = d.get("rect")
        if not rect:
            continue
        rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rh <= 2.5 and rw >= 20.0:
            rule_lines.append(((ry0 + ry1) / 2.0, rx0, rx1))
        elif 10.0 <= rw < page_w * 0.85 and 10.0 <= rh < page_h * 0.45:
            enclosing_boxes.append((rx0, ry0, rx1, ry1))
        elif d.get("fill") is not None and 60.0 <= rw < page_w * 0.85 and rh >= page_h * 0.45:
            panel_rects.append((rx0, ry0, rx1, ry1))

    for u in units:
        ux0, uy0, ux1, uy1 = u.bbox
        col = _find_column(u.lines[0], cols)
        limit_x0 = min(col[0], ux0)
        limit_x1 = max(col[1], ux1)

        # Allow left-aligned headings/items to use enclosing sidebar panel or underline rule width
        for px0, py0, px1, py1 in panel_rects:
            if px0 - 2 <= ux0 and ux1 <= px1 + 2 and py0 - 2 <= uy0 and uy1 <= py1 + 2:
                limit_x1 = max(limit_x1, px1 - 14.0)
        for ry, rx0, rx1 in rule_lines:
            if uy1 - 1.0 <= ry <= uy1 + 14.0 and abs(rx0 - ux0) <= 12.0:
                limit_x1 = max(limit_x1, rx1)

        # Clamp to enclosing border/pill/card if smaller than column
        for bx0, by0, bx1, by1 in enclosing_boxes:
            if bx0 - 2 <= ux0 and ux1 <= bx1 + 2 and by0 - 2 <= uy0 and uy1 <= by1 + 2:
                limit_x0 = max(limit_x0, bx0 + 3.0)
                limit_x1 = min(limit_x1, bx1 - 3.0)

        # Clamp horizontally against obstacles on overlapping vertical band
        for ox0, oy0, ox1, oy1 in obstacles:
            # Skip obstacles belonging to this unit's own lines
            if ox0 >= ux0 - 0.5 and ox1 <= ux1 + 0.5 and oy0 >= uy0 - 0.5 and oy1 <= uy1 + 0.5:
                continue
            if min(uy1, oy1) - max(uy0, oy0) > -1.0:
                if ox0 >= ux1 - 1.5:
                    limit_x1 = min(limit_x1, ox0 - 7.0)
                elif ox1 <= ux0 + 1.5:
                    limit_x0 = max(limit_x0, ox1 + 7.0)

        if u.alignment == "left":
            u.available_width = max(ux1 - ux0, limit_x1 - ux0)
        elif u.alignment == "right":
            u.available_width = max(ux1 - ux0, ux1 - limit_x0)
        else:
            mid = (ux0 + ux1) / 2.0
            half = max((ux1 - ux0) / 2.0, min(mid - limit_x0, limit_x1 - mid))
            u.available_width = 2.0 * half

        # Clamp vertically against elements below within the unit's horizontal span
        check_x1 = ux0 + u.available_width if u.alignment == "left" else ux1
        check_x0 = ux1 - u.available_width if u.alignment == "right" else ux0
        limit_y1 = page_h - 18.0
        for ox0, oy0, ox1, oy1 in obstacles:
            if oy0 >= uy1 - 1.5 and min(check_x1, ox1) - max(check_x0, ox0) > 2.0:
                limit_y1 = min(limit_y1, oy0 - 2.0)

        for ry, rx0, rx1 in rule_lines:
            if ry >= uy1 - 0.5 and min(check_x1, rx1) - max(check_x0, rx0) > 8.0:
                limit_y1 = min(limit_y1, ry - 2.0)

        for bx0, by0, bx1, by1 in enclosing_boxes:
            if bx0 - 2 <= ux0 and ux1 <= bx1 + 2 and by0 - 2 <= uy0 and uy1 <= by1 + 2:
                limit_y1 = min(limit_y1, by1 - 2.0)

        u.available_height = max(uy1 - uy0, limit_y1 - uy0)


def extract_page_units(page: pymupdf.Page, page_index: int) -> tuple[list[TranslatableUnit], int]:
    """Extract logical TranslatableUnits and protected span count from a PDF page."""
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_DEHYPHENATE
    raw = page.get_text("dict", flags=flags)

    protected_counter = [0]
    all_segments: list[LineSegment] = []
    anchor_bullets: list[tuple[float, float, float, float]] = []

    for block in raw.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for raw_line in block.get("lines", []):
            segs, anchors = _split_line_into_segments(raw_line, protected_counter)
            all_segments.extend(segs)
            anchor_bullets.extend(anchors)

    if not all_segments:
        return [], protected_counter[0]

    page_w = float(page.rect.width)
    cols = _detect_column_ranges(all_segments, page_w)
    _assign_alignments(all_segments, cols, page_w)

    # Sort column-by-column (top to bottom) so paragraph grouping respects reading flow
    def _col_sort_key(seg: LineSegment) -> tuple[int, float, float]:
        col = _find_column(seg, cols)
        try:
            cidx = cols.index(col)
        except ValueError:
            cidx = 0
        return (cidx, round(seg.origin_y, 1), seg.bbox[0])

    ordered = sorted(all_segments, key=_col_sort_key)

    grouped: list[list[LineSegment]] = []
    hanging_x0s: list[float | None] = []
    for seg in ordered:
        if seg.skip_translation:
            continue
        col = _find_column(seg, cols)
        if grouped and _find_column(grouped[-1][-1], cols) == col:
            can_merge, hang_x0 = _can_merge_lines(grouped[-1][-1], seg, col, anchor_bullets)
            if can_merge:
                grouped[-1].append(seg)
                if hanging_x0s[-1] is None and hang_x0 is not None:
                    hanging_x0s[-1] = hang_x0
                continue
        grouped.append([seg])
        hanging_x0s.append(None)

    units: list[TranslatableUnit] = []
    for idx, (lines, hang_x0) in enumerate(zip(grouped, hanging_x0s)):
        ux0 = min(l.bbox[0] for l in lines)
        uy0 = min(l.bbox[1] for l in lines)
        ux1 = max(l.bbox[2] for l in lines)
        uy1 = max(l.bbox[3] for l in lines)

        if len(lines) >= 2:
            diffs = [lines[i + 1].origin_y - lines[i].origin_y for i in range(len(lines) - 1)]
            valid_diffs = [d for d in diffs if d > 0]
            line_height = float(median(valid_diffs)) if valid_diffs else lines[0].dominant_style.size * 1.25
        else:
            line_height = lines[0].dominant_style.size * 1.25

        redact_rects = [l.bbox for l in lines]
        units.append(
            TranslatableUnit(
                unit_id=f"p{page_index}_u{idx}",
                page_index=page_index,
                lines=lines,
                bbox=(ux0, uy0, ux1, uy1),
                alignment=lines[0].alignment,
                available_width=ux1 - ux0,
                available_height=uy1 - uy0,
                line_height=line_height,
                bullet_prefix=lines[0].bullet_prefix,
                cont_x0=hang_x0,
                redact_rects=redact_rects,
            )
        )

    drawings = page.get_drawings()
    _compute_available_bounds(units, all_segments, anchor_bullets, drawings, cols, page.rect)
    return units, protected_counter[0]
