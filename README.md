# CV Translator (EN ⇄ FR, Format-Preserving)

[![CI](https://github.com/Nabil-777/cvtranslator/actions/workflows/ci.yml/badge.svg)](https://github.com/Nabil-777/cvtranslator/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-CV%20Studio%20UI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyMuPDF](https://img.shields.io/badge/PyMuPDF-Layout%20Engine-FF6F00)](https://pymupdf.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-00BABC.svg)](LICENSE)

Translate PDF CVs between **English** and **French** while keeping the exact original page format, layout, columns, colored backgrounds, divider lines, clickable links, icons, and matching typography.

```mermaid
flowchart LR
    PDF["Input PDF CV\n(EN or FR)"] --> Extract["Layout & Span Extractor\n(Columns, Dates, Bullets, Links)"]
    Extract --> Protect["Tech Term & Entity Guard\n(Preserve Stack & Names)"]
    Protect --> Trans["Translation Engine\n(Free / OpenAI / DeepL / Ollama)"]
    Trans --> Render["Non-Destructive PDF Renderer\n(Transparent Redact + Font Match + Auto-Fit)"]
    Render --> Out["Translated PDF CV\n+ Side-by-Side Web Studio"]
```

## Features

- **Format-Preserving PDF Pipeline**:
  - Uses non-destructive transparent text redaction (`fill=False`, preserving all vector graphics, colored sidebars, rules, images, and icon-font glyphs).
  - Splits left/right rows cleanly (e.g. job title on the left + right-aligned date on the right) and groups multi-line wrapped bullets into coherent paragraphs so French/English grammar translates naturally.
  - Preserves inline styling (`<b>bold</b>`, *italic*, colors) inside sentences/bullets.
  - Reuses embedded fonts when glyph coverage permits, or resolves metric-compatible Unicode fonts (`Lato`, `Liberation Sans/Serif/Mono`, `Latin Modern` for LaTeX PDFs, `TeX Gyre`, etc.) so French accents (`é, è, ê, ç, à, ù, î, ô, œ`) render cleanly.
  - Restores clickable links (LinkedIn, GitHub, email) and gently auto-fits blocks if longer French translations would collide or overflow a page.
- **Tech & Keyword Protection**:
  - Automatically preserves industry/tech keywords (`Frontend`, `Backend`, `Full-stack`, `DevOps`, `Cloud`, `CI/CD`, `React`, `Docker`, `Kubernetes`, `TypeScript`, `Python`, etc.) plus custom names/companies (`--preserve`).
- **Zero-Config Free Mode + Pro API Support**:
  - Works out of the box with `google_free` (no API key required).
  - Supports `openai` (OpenAI, Gemini OpenAI-compat, OpenRouter, or local Ollama) and `deepl` for strict length-budgeted CV terminology.
- **CLI & Local Web UI (CV Studio)**:
  - Drag-and-drop web UI with instant PDF inspection, tag-chip keyword protection, **Side-by-Side** & interactive **Overlay Slider** comparisons, dark/light themes, and EN/FR UI toggle.

## Installation & Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

## Usage

### Local Web UI (Recommended)

```bash
.venv/bin/cv-translate --web
# Open http://127.0.0.1:8000 in your browser
```

### Command Line

```bash
# Auto-detect language and translate EN <-> FR
.venv/bin/cv-translate my_cv.pdf

# Explicit target and preserved names/terms
.venv/bin/cv-translate my_cv.pdf -t fr -o my_cv_fr.pdf --preserve "John Doe,Datadog"

# Using OpenAI / compatible API for concise CV wording
.venv/bin/cv-translate my_cv.pdf -t fr -b openai --api-key "$OPENAI_API_KEY" --model gpt-4o-mini
```

## Running Tests

```bash
.venv/bin/pytest
```
