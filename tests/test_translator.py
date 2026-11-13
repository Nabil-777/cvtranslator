"""Tests for language detection, entity protection, inline style tags, and translation."""

from __future__ import annotations

from cv_translator.models import LineSegment, SpanStyle, StyledRun, TranslatableUnit, TranslationConfig
from cv_translator.translator import (
    _has_translatable_words,
    _parse_tagged_translation,
    _protect_entities,
    _restore_entities,
    _serialize_runs_for_translation,
    detect_language,
    translate_units,
)


def test_detect_language():
    en_cv = "WORK EXPERIENCE\nSenior Software Engineer\nBuilt scalable APIs and led a team of 5 engineers."
    fr_cv = "EXPÉRIENCE PROFESSIONNELLE\nIngénieur Logiciel Senior\nConception et développement d'API évolutives pour le réseau."
    assert detect_language(en_cv) == "en"
    assert detect_language(fr_cv) == "fr"


def test_protect_and_restore_entities():
    text = "Reach John Doe at john@acme.io or https://github.com/johndoe for Python tools."
    protected, placeholders = _protect_entities(text, ["John Doe", "Python"])
    assert "john@acme.io" not in protected
    assert "https://github.com/johndoe" not in protected
    assert "John Doe" not in protected
    assert "Python" not in protected
    restored = _restore_entities(protected, placeholders)
    assert restored == text


def test_inline_tag_serialization_and_parsing():
    reg = SpanStyle(font_name="Lato-Regular", size=10.0, flags=0, color=(0.0, 0.0, 0.0))
    bold = SpanStyle(font_name="Lato-Bold", size=10.0, flags=16, color=(0.0, 0.0, 0.0))
    runs = [
        StyledRun("Built ", reg, (0, 0, 20, 10), (0, 8)),
        StyledRun("automated", bold, (20, 0, 60, 10), (20, 8)),
        StyledRun(" tools.", reg, (60, 0, 90, 10), (60, 8)),
    ]
    tagged, tag_map = _serialize_runs_for_translation(runs, reg)
    assert tagged == "Built <b>automated</b> tools."
    assert "b" in tag_map

    parsed = _parse_tagged_translation("Créé des outils <b>automatisés</b>.", reg, tag_map)
    assert parsed == [("Créé des outils ", reg), ("automatisés", bold), (".", reg)]


def test_translate_units_preserves_bullet_and_inline_bold():
    reg = SpanStyle(font_name="Lato-Regular", size=10.0, flags=0, color=(0.0, 0.0, 0.0))
    bold = SpanStyle(font_name="Lato-Bold", size=10.0, flags=16, color=(0.0, 0.0, 0.0))
    line = LineSegment(
        runs=[
            StyledRun("• Built ", reg, (0, 0, 40, 10), (0, 8)),
            StyledRun("network", bold, (40, 0, 80, 10), (40, 8)),
            StyledRun(" tools", reg, (80, 0, 110, 10), (80, 8)),
        ],
        bbox=(0, 0, 110, 10),
        origin_y=8.0,
        bullet_prefix="• ",
    )
    unit = TranslatableUnit(
        unit_id="u0",
        page_index=0,
        lines=[line],
        bbox=(0, 0, 110, 10),
        alignment="left",
        available_width=300.0,
        available_height=20.0,
        line_height=12.0,
        bullet_prefix="• ",
    )

    cfg = TranslationConfig(source_lang="en", target_lang="fr", backend="mock")
    src = translate_units([unit], cfg)
    assert src == "en"
    full_txt = "".join(t for t, _ in unit.translated_runs)
    assert full_txt.startswith("• ")
    assert "réseau" in full_txt
    assert any(st.is_bold and "réseau" in txt for txt, st in unit.translated_runs)


def test_tech_keyword_protection_and_spacing_guard():
    # Unambiguous tech terms protected regardless of case
    text = "Built Frontend and Full-stack apps with React, TypeScript, and Docker."
    protected, placeholders = _protect_entities(text, [], preserve_tech_keywords=True)
    for kw in ("Frontend", "Full-stack", "React", "TypeScript", "Docker"):
        assert kw not in protected
    # Lowercase normal verb 'react' should NOT be captured as React framework
    prose = "Help teams react fast to outages."
    prot_prose, _ = _protect_entities(prose, [], preserve_tech_keywords=True)
    assert "react" in prot_prose

    # Contextual skill list protects short names like Go, Vue, Spring
    skills = "React, Go, Vue, Spring, Docker"
    prot_skills, ph_skills = _protect_entities(skills, [], preserve_tech_keywords=True)
    assert not _has_translatable_words(prot_skills)
    assert _restore_entities(prot_skills, ph_skills) == skills

    # Spacing guard keeps apostrophe tight while fixing dropped space after placeholder
    p_title, ph_title = _protect_entities("Frontend Architecture", [], preserve_tech_keywords=True)
    assert _restore_entities(p_title.replace(" ", ""), ph_title) == "Frontend Architecture"
    p_fr, ph_fr = _protect_entities("Création d'API", [], preserve_tech_keywords=True)
    assert _restore_entities(p_fr, ph_fr) == "Création d'API"
