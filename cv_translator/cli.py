"""Command-line interface for CV PDF translation and launching the local web UI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pymupdf

from cv_translator.models import TranslationConfig
from cv_translator.pipeline import translate_pdf
from cv_translator.translator import detect_language


def _infer_target_lang(pdf_path: Path) -> str:
    doc = pymupdf.open(str(pdf_path))
    sample = "\n".join(page.get_text("text") for page in doc)
    doc.close()
    detected = detect_language(sample)
    return "fr" if detected == "en" else "en"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cv-translate",
        description="Translate a PDF CV between English and French while preserving exact page format, fonts, and layout.",
    )
    parser.add_argument("input", nargs="?", help="Input CV PDF path")
    parser.add_argument("-o", "--output", help="Output translated PDF path")
    parser.add_argument(
        "-s",
        "--source",
        choices=["auto", "en", "fr"],
        default="auto",
        help="Source language (default: auto)",
    )
    parser.add_argument(
        "-t",
        "--target",
        choices=["en", "fr"],
        default=None,
        help="Target language (default: opposite of detected language)",
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=["google_free", "openai", "deepl", "mock"],
        default="google_free",
        help="Translation engine (default: google_free)",
    )
    parser.add_argument("--api-key", default=None, help="API key for openai/deepl backends")
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL (e.g. Ollama/Gemini)")
    parser.add_argument("--model", default=None, help="Model name for openai backend (default: gpt-4o-mini)")
    parser.add_argument(
        "--preserve",
        default="",
        help="Comma-separated extra names/terms to keep untranslated (e.g. 'John Doe,Datadog')",
    )
    parser.add_argument(
        "--no-preserve-tech",
        action="store_true",
        help="Also translate technical keywords (Frontend, Backend, DevOps, React, Docker...)",
    )
    parser.add_argument("--no-auto-fit", action="store_true", help="Disable slight font downscaling when text overflows")
    parser.add_argument("--web", action="store_true", help="Launch local drag-and-drop web UI instead of CLI translation")
    parser.add_argument("--host", default="127.0.0.1", help="Web UI host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Web UI port (default: 8000)")

    args = parser.parse_args(argv)

    if args.web:
        import uvicorn
        from cv_translator.web import app

        print(f"Starting CV Translator Web UI at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if not args.input:
        parser.print_help()
        return 1

    in_path = Path(args.input).expanduser().resolve()
    if not in_path.exists():
        print(f"Error: file not found: {in_path}", file=sys.stderr)
        return 2

    target_lang = args.target or (
        "fr" if args.source == "en" else ("en" if args.source == "fr" else _infer_target_lang(in_path))
    )
    out_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else in_path.with_name(f"{in_path.stem}_{target_lang}{in_path.suffix}")
    )
    preserve_terms = [t.strip() for t in args.preserve.split(",") if t.strip()]

    config = TranslationConfig(
        source_lang=args.source,
        target_lang=target_lang,  # type: ignore[arg-type]
        backend=args.backend,
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        preserve_terms=preserve_terms,
        preserve_tech_keywords=not args.no_preserve_tech,
        auto_fit=not args.no_auto_fit,
    )

    report = translate_pdf(in_path, out_path, config)
    print(f"Translated {report.detected_source_lang.upper()} -> {report.target_lang.upper()}: {report.output_path}")
    print(f"Pages: {report.page_count_input} -> {report.page_count_output} | Backend: {report.backend}")
    for ps in report.pages:
        fonts_str = ", ".join(ps.fonts_used[:5]) + (" ..." if len(ps.fonts_used) > 5 else "")
        print(
            f"  Page {ps.page_index + 1}: {ps.translated_units} blocks translated, "
            f"{ps.protected_spans} icons/non-text kept, {ps.scaled_units} auto-fitted | Fonts: {fonts_str}"
        )
    for w in report.warnings:
        print(f"  Note: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
