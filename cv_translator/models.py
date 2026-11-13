"""Data models for PDF layout extraction, translation, and rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Alignment = Literal["left", "center", "right"]
LanguageCode = Literal["auto", "en", "fr"]
BackendType = Literal["google_free", "openai", "deepl", "mock"]


@dataclass(frozen=True)
class SpanStyle:
    """Visual styling attributes of a PDF text run."""

    font_name: str
    size: float
    flags: int
    color: tuple[float, float, float]

    @property
    def is_bold(self) -> bool:
        name = self.font_name.lower()
        return bool(self.flags & 16) or any(
            k in name for k in ("bold", "semibold", "demibold", "demi", "black", "heavy", "medi", "cmbx", "sfbx")
        )

    @property
    def is_italic(self) -> bool:
        name = self.font_name.lower()
        return bool(self.flags & 2) or any(
            k in name for k in ("italic", "oblique", "slant", "cmti", "cmsl", "sfti")
        )

    @property
    def is_mono(self) -> bool:
        name = self.font_name.lower()
        return bool(self.flags & 8) or any(
            k in name for k in ("mono", "courier", "consola", "fira", "hack", "menlo", "code", "cursor", "cmtt")
        )

    @property
    def is_serif(self) -> bool:
        if self.is_mono:
            return False
        name = self.font_name.lower()
        if any(k in name for k in ("sans", "arial", "helvetica", "calibri", "lato", "roboto", "inter", "heros", "cantarell", "quicksand", "sfss", "cmss", "lmsans")):
            if "slab" not in name:
                return False
        return bool(self.flags & 4) or any(
            k in name
            for k in (
                "serif",
                "times",
                "roman",
                "georgia",
                "garamond",
                "cambria",
                "caladea",
                "palatino",
                "pagella",
                "termes",
                "bonum",
                "schola",
                "slab",
                "charter",
                "bookman",
                "utopia",
                "cmr",
                "cmbx",
                "cmti",
                "sfrm",
                "sfbx",
                "p052",
                "c059",
            )
        )

    def bucket_key(self) -> tuple[bool, bool, bool, bool, float, tuple[float, float, float]]:
        """Group compatible inline styles for tag preservation."""
        return (
            self.is_bold,
            self.is_italic,
            self.is_mono,
            self.is_serif,
            round(self.size, 1),
            tuple(round(c, 2) for c in self.color),
        )


@dataclass
class StyledRun:
    """A piece of text sharing a single style within a line or paragraph."""

    text: str
    style: SpanStyle
    bbox: tuple[float, float, float, float]
    origin: tuple[float, float]


@dataclass
class LineSegment:
    """A single horizontal visual segment extracted from a PDF line."""

    runs: list[StyledRun]
    bbox: tuple[float, float, float, float]
    origin_y: float
    alignment: Alignment = "left"
    bullet_prefix: str = ""
    text_x0: float | None = None
    skip_translation: bool = False

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)

    @property
    def dominant_style(self) -> SpanStyle:
        best = max(self.runs, key=lambda r: len(r.text.strip()) or 1)
        return best.style


@dataclass
class TranslatableUnit:
    """A logical paragraph, heading, bullet item, or single field to translate and re-render."""

    unit_id: str
    page_index: int
    lines: list[LineSegment]
    bbox: tuple[float, float, float, float]
    alignment: Alignment
    available_width: float
    available_height: float
    line_height: float
    bullet_prefix: str = ""
    cont_x0: float | None = None
    redact_rects: list[tuple[float, float, float, float]] = field(default_factory=list)
    translated_runs: list[tuple[str, SpanStyle]] = field(default_factory=list)
    scale_used: float = 1.0

    @property
    def first_baseline_y(self) -> float:
        return self.lines[0].origin_y

    @property
    def dominant_style(self) -> SpanStyle:
        counts: dict[tuple[str, float, int, tuple[float, float, float]], tuple[int, SpanStyle]] = {}
        for line in self.lines:
            for r in line.runs:
                key = (r.style.font_name, round(r.style.size, 2), r.style.flags, r.style.color)
                prev = counts.get(key, (0, r.style))
                counts[key] = (prev[0] + len(r.text.strip()), r.style)
        return max(counts.values(), key=lambda x: x[0])[1]

    @property
    def raw_text(self) -> str:
        joined = " ".join(line.text.strip() for line in self.lines if line.text.strip())
        return " ".join(joined.split())


@dataclass
class TranslationConfig:
    """Configuration options controlling CV translation and layout fitting."""

    source_lang: LanguageCode = "auto"
    target_lang: Literal["en", "fr"] = "fr"
    backend: BackendType = "google_free"
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    preserve_terms: list[str] = field(default_factory=list)
    preserve_tech_keywords: bool = True
    auto_fit: bool = True
    min_font_scale: float = 0.76
    concise_mode: bool = True


@dataclass
class PageSummary:
    """Per-page extraction and rendering diagnostics."""

    page_index: int
    total_units: int
    translated_units: int
    scaled_units: int
    protected_spans: int
    fonts_used: list[str] = field(default_factory=list)


@dataclass
class TranslationReport:
    """Summary returned after translating a PDF CV."""

    input_path: str
    output_path: str
    detected_source_lang: str
    target_lang: str
    backend: str
    page_count_input: int
    page_count_output: int
    pages: list[PageSummary] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    preview_images_before: list[str] = field(default_factory=list)
    preview_images_after: list[str] = field(default_factory=list)
