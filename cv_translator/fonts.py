"""PDF embedded font inspection and metric-compatible system font resolution."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pymupdf

from cv_translator.models import SpanStyle

_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
_STYLE_SPLIT_RE = re.compile(r"[-_,/\s]+")
_VALID_EXTS = {".ttf", ".otf", ".ttc"}

# Map common CV font family names (lowercased, stripped) -> preferred installed families.
_FONT_FAMILY_ALIASES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("arial", "helvetica", "neuehaas", "arimo", "swiss", "helv"), ("Liberation Sans", "TeX Gyre Heros", "Nimbus Sans", "FreeSans", "DejaVu Sans")),
    (("calibri", "carlito", "segoeui", "tahoma", "verdana", "trebuchet"), ("Lato", "Liberation Sans", "Cantarell", "DejaVu Sans")),
    (("roboto", "inter", "opensans", "sourcesans", "montserrat", "poppins", "nunito", "worksans", "dm sans", "dmsans", "plusjakarta"), ("Lato", "Cantarell", "Liberation Sans", "DejaVu Sans")),
    (("lato",), ("Lato", "Liberation Sans")),
    (("quicksand",), ("Quicksand", "Lato", "Cantarell")),
    (("cantarell",), ("Cantarell", "Lato")),
    (("robotoslab",), ("Roboto Slab", "Liberation Serif")),
    (("times", "timesnewroman", "tnr", "nimbusroman", "tinos"), ("Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "FreeSerif", "DejaVu Serif")),
    (("cambria", "caladea", "georgia", "garamond", "baskerville", "minion", "merriweather", "lora"), ("TeX Gyre Termes", "Liberation Serif", "TeX Gyre Pagella", "DejaVu Serif")),
    (("palatino", "bookantiqua", "pagella", "p052"), ("TeX Gyre Pagella", "P052", "Liberation Serif")),
    (("courier", "couriernew", "consolas", "menlo", "monaco", "cascadia", "jetbrains", "sourcecode"), ("Liberation Mono", "TeX Gyre Cursor", "Nimbus Mono PS", "Fira Code", "DejaVu Sans Mono")),
    (("firacode", "firamono"), ("Fira Code", "DejaVu Sans Mono", "Liberation Mono")),
    (("hack",), ("Hack", "DejaVu Sans Mono")),
    # LaTeX / Computer Modern / Latin Modern families
    (("lmroman", "cmr", "cmbx", "cmti", "cmsl", "sfrm", "sfbx", "sfti", "ecrm", "ecbx", "ecti"), ("Latin Modern Roman", "TeX Gyre Termes", "Liberation Serif")),
    (("lmsans", "cmss", "sfss", "ecss"), ("Latin Modern Sans", "Lato", "Liberation Sans")),
    (("lmmono", "cmtt", "sftt", "ectt"), ("Latin Modern Mono", "Liberation Mono", "DejaVu Sans Mono")),
]


@dataclass(frozen=True)
class SystemFontEntry:
    family: str
    style: str
    path: str
    weight_score: int
    is_italic: bool


def _normalize_name(name: str) -> str:
    clean = _SUBSET_PREFIX_RE.sub("", name.strip())
    return re.sub(r"[^a-z0-9]", "", clean.lower())


def _strip_subset_prefix(name: str) -> str:
    return _SUBSET_PREFIX_RE.sub("", name.strip())


def _weight_from_style_tokens(tokens: set[str], raw_name: str) -> int:
    lower = raw_name.lower()
    if "black" in tokens or "heavy" in tokens or "extrablack" in lower:
        return 900
    if "extrabold" in lower or "ultrabold" in lower:
        return 800
    if "bold" in tokens or "cmbx" in lower or "sfbx" in lower:
        return 700
    if "semibold" in lower or "demibold" in lower or "demi" in tokens:
        return 600
    if "medium" in tokens or "medi" in tokens:
        return 500
    if "light" in tokens and "extralight" not in lower:
        return 300
    if "extralight" in lower or "thin" in tokens or "hairline" in tokens:
        return 200
    return 400


@lru_cache(maxsize=1)
def _load_system_font_index() -> list[SystemFontEntry]:
    entries: list[SystemFontEntry] = []
    try:
        out = subprocess.check_output(
            ["fc-list", "--format=%{family}\t%{style}\t%{file}\n"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return entries

    seen: set[tuple[str, str]] = set()
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        fam_raw, style_raw, filepath = parts
        ext = Path(filepath).suffix.lower()
        if ext not in _VALID_EXTS:
            continue
        # Skip variable / sample / weird non-text fonts
        if "[" in filepath or "Math" in fam_raw or "Emoji" in fam_raw or "Sample" in fam_raw or "Unifont" in fam_raw:
            continue
        # Skip 5/6/7/8/9/12/17 duplicate optical sizes of Latin Modern except 10pt default
        if "Latin Modern" in fam_raw:
            fname = Path(filepath).name.lower()
            if "10-" not in fname and "10." not in fname:
                continue

        style_tokens = {t for t in _STYLE_SPLIT_RE.split(style_raw.lower()) if t}
        is_italic = any(t in style_tokens for t in ("italic", "oblique", "slanted", "italique"))
        weight = _weight_from_style_tokens(style_tokens, style_raw + " " + Path(filepath).stem)

        for fam in fam_raw.split(","):
            fam_clean = fam.strip()
            if not fam_clean:
                continue
            key = (fam_clean, filepath)
            if key in seen:
                continue
            seen.add(key)
            entries.append(
                SystemFontEntry(
                    family=fam_clean,
                    style=style_raw,
                    path=filepath,
                    weight_score=weight,
                    is_italic=is_italic,
                )
            )
    return entries


@lru_cache(maxsize=256)
def _load_font_from_file(path: str) -> pymupdf.Font:
    return pymupdf.Font(fontfile=path)


def font_covers_text(font: pymupdf.Font, text: str) -> bool:
    """Return True if font contains non-zero glyph IDs for every printable char in text."""
    for ch in text:
        if ch.isspace():
            continue
        try:
            if font.has_glyph(ord(ch)) <= 0:
                return False
        except Exception:
            return False
    return True


def _extract_target_weight(style: SpanStyle) -> int:
    name_clean = _strip_subset_prefix(style.font_name)
    tokens = {t for t in _STYLE_SPLIT_RE.split(name_clean.lower()) if t}
    w = _weight_from_style_tokens(tokens, name_clean)
    if w == 400 and style.is_bold:
        return 700
    return w


def _pick_best_variant(family_name: str, target_weight: int, is_italic: bool) -> SystemFontEntry | None:
    norm_fam = _normalize_name(family_name)
    candidates = [e for e in _load_system_font_index() if _normalize_name(e.family) == norm_fam]
    if not candidates:
        return None
    # Prefer exact italic match, then closest weight (preferring non-condensed unless requested)
    return min(
        candidates,
        key=lambda e: (
            0 if e.is_italic == is_italic else 1,
            1 if "condensed" in e.style.lower() or "narrow" in e.style.lower() else 0,
            abs(e.weight_score - target_weight),
        ),
    )


class FontResolver:
    """Resolves original PDF span styles to PyMuPDF Font objects preserving style and glyph coverage."""

    def __init__(self, doc: pymupdf.Document) -> None:
        self.doc = doc
        self._embedded_cache: dict[str, pymupdf.Font | None] = {}
        self._resolved_cache: dict[tuple[int, str, bool, bool, bool, bool, int], pymupdf.Font] = {}
        self._fallback_font = self._get_universal_fallback()
        self._page_font_xrefs: dict[int, dict[str, int]] = {}

    def _get_universal_fallback(self) -> pymupdf.Font:
        for fam in ("DejaVu Sans", "FreeSans", "Liberation Sans"):
            entry = _pick_best_variant(fam, 400, False)
            if entry:
                try:
                    return _load_font_from_file(entry.path)
                except Exception:
                    continue
        return pymupdf.Font("helv")

    def _index_page_fonts(self, page_index: int) -> dict[str, int]:
        if page_index in self._page_font_xrefs:
            return self._page_font_xrefs[page_index]
        mapping: dict[str, int] = {}
        page = self.doc[page_index]
        for font_info in page.get_fonts(full=True):
            xref = font_info[0]
            base_name = font_info[3] or ""
            ref_name = font_info[4] or ""
            if base_name:
                mapping[base_name] = xref
                mapping[_strip_subset_prefix(base_name)] = xref
                mapping[_normalize_name(base_name)] = xref
            if ref_name:
                mapping[ref_name] = xref
        self._page_font_xrefs[page_index] = mapping
        return mapping

    def _try_embedded_font(self, page_index: int, font_name: str, text: str) -> pymupdf.Font | None:
        clean_name = _strip_subset_prefix(font_name)
        xrefs = self._index_page_fonts(page_index)
        xref = xrefs.get(font_name) or xrefs.get(clean_name) or xrefs.get(_normalize_name(font_name))
        if not xref:
            return None

        # Check if the PDF's font entry is visibly subsetted (6 uppercase prefix + '+')
        is_subset = any(
            _SUBSET_PREFIX_RE.match(info[3] or "")
            for info in self.doc[page_index].get_fonts(full=True)
            if info[0] == xref
        )
        cache_key = f"{xref}:{font_name}"
        if cache_key not in self._embedded_cache:
            loaded: pymupdf.Font | None = None
            try:
                _name, ext, _ftype, buf = self.doc.extract_font(xref)
                if buf and ext in ("ttf", "otf", "cff", "pfb", "t1"):
                    cand = pymupdf.Font(fontbuffer=buf)
                    # Subsetted PDF fonts frequently strip Unicode cmaps; verify basic ASCII letters too.
                    if not is_subset and font_covers_text(cand, "aeiorst"):
                        loaded = cand
                    elif is_subset and font_covers_text(cand, "aeiorst"):
                        loaded = cand
            except Exception:
                loaded = None
            self._embedded_cache[cache_key] = loaded

        emb = self._embedded_cache[cache_key]
        if emb is not None and font_covers_text(emb, text):
            return emb
        return None

    def _candidate_families(self, style: SpanStyle) -> list[str]:
        norm = _normalize_name(style.font_name)
        clean_raw = _strip_subset_prefix(style.font_name)
        base_guess = re.split(r"[-,_]", clean_raw)[0].strip()

        families: list[str] = []
        if base_guess:
            families.append(base_guess)

        for needles, targets in _FONT_FAMILY_ALIASES:
            if any(n in norm for n in needles):
                families.extend(targets)

        if style.is_mono:
            families.extend(["Liberation Mono", "TeX Gyre Cursor", "Nimbus Mono PS", "DejaVu Sans Mono"])
        elif style.is_serif:
            families.extend(["Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"])
        else:
            families.extend(["Liberation Sans", "Lato", "TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"])

        families.extend(["DejaVu Sans", "FreeSans"])
        # Deduplicate preserving order
        seen: set[str] = set()
        out: list[str] = []
        for f in families:
            k = _normalize_name(f)
            if k not in seen:
                seen.add(k)
                out.append(f)
        return out

    def resolve(self, page_index: int, style: SpanStyle, text: str) -> tuple[pymupdf.Font, str]:
        """Resolve best PyMuPDF Font + human-readable font label for `style` covering `text`."""
        # 1. Prefer exact embedded PDF font if full glyphs exist
        embedded = self._try_embedded_font(page_index, style.font_name, text)
        if embedded is not None:
            return embedded, f"{_strip_subset_prefix(style.font_name)} (embedded)"

        # 2. Resolve closest matching system font with full glyph coverage
        weight = _extract_target_weight(style)
        for fam in self._candidate_families(style):
            entry = _pick_best_variant(fam, weight, style.is_italic)
            if not entry:
                continue
            try:
                f = _load_font_from_file(entry.path)
            except Exception:
                continue
            if font_covers_text(f, text):
                return f, f"{entry.family} ({entry.style})"

        # 3. Last-resort fallback
        if font_covers_text(self._fallback_font, text):
            return self._fallback_font, "DejaVu Sans (fallback)"
        return pymupdf.Font("helv"), "Helvetica (builtin)"

    def split_by_glyph_coverage(
        self, page_index: int, style: SpanStyle, text: str
    ) -> list[tuple[str, pymupdf.Font, str]]:
        """Resolve a single font if possible, or split out rare symbols onto fallback font."""
        font, label = self.resolve(page_index, style, text)
        if font_covers_text(font, text):
            return [(text, font, label)]

        # Resolve primary font for ASCII/French prose and split unsupported symbols onto fallback
        primary_font, primary_label = self.resolve(page_index, style, "Équipe française ABC")
        segments: list[tuple[str, pymupdf.Font, str]] = []
        buf: list[str] = []
        cur_font = primary_font
        cur_label = primary_label

        for ch in text:
            if ch.isspace() or font_covers_text(primary_font, ch):
                target_font, target_label = primary_font, primary_label
            elif font_covers_text(self._fallback_font, ch):
                target_font, target_label = self._fallback_font, "DejaVu Sans (symbol fallback)"
            else:
                target_font, target_label = primary_font, primary_label

            if target_font is cur_font:
                buf.append(ch)
            else:
                if buf:
                    segments.append(("".join(buf), cur_font, cur_label))
                buf = [ch]
                cur_font, cur_label = target_font, target_label

        if buf:
            segments.append(("".join(buf), cur_font, cur_label))
        return segments
