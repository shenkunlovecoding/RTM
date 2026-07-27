#!/usr/bin/env python3
"""Convert academic PDFs to layout-aware, portable Markdown.

The heavy lifting is intentionally delegated to PyMuPDF4LLM with the optional
PyMuPDF Layout backend.  This preserves multi-column reading order, headings,
tables, figures, and equation images much better than concatenating PDF text
spans by their coordinates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import sys
from typing import Any

PAPERS_DIR = Path("papers")
OUTPUT_DIR = Path("papers_md")

_MARKDOWN_DECORATION = re.compile(r"[#*_`~]+")
_HTML_TAG = re.compile(r"<[^>]+>")
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?(\d{1,4})$", re.IGNORECASE)


def _load_backend() -> tuple[Any, Any]:
    """Load the layout engine with an actionable dependency error."""
    try:
        # Importing this module activates the ONNX layout model used by
        # PyMuPDF4LLM. It must happen before importing pymupdf4llm.
        import pymupdf
        import pymupdf.layout  # noqa: F401
        import pymupdf4llm
    except ImportError as exc:
        raise RuntimeError(
            "Missing PDF conversion dependencies. Install them with:\n"
            "  python3 -m pip install -r requirements-pdf.txt"
        ) from exc
    return pymupdf4llm, pymupdf


def _deduplicate_mupdf_warnings(raw_warnings: str) -> list[str]:
    """Collapse MuPDF's repeated low-level diagnostics into readable lines."""
    counts = Counter(
        line.strip()
        for line in raw_warnings.splitlines()
        if line.strip()
    )
    return [
        f"{message} (repeated {count}x)" if count > 1 else message
        for message, count in counts.items()
    ]


def _normalise_edge_line(line: str) -> str:
    """Normalise a candidate header/footer without changing body text."""
    line = _HTML_TAG.sub("", line)
    line = _MARKDOWN_DECORATION.sub("", line)
    return re.sub(r"\s+", " ", line).strip().casefold()


def _nonempty_line_indices(text: str) -> list[int]:
    return [i for i, line in enumerate(text.splitlines()) if line.strip()]


def detect_repeated_edge_lines(
    page_texts: list[str],
    *,
    edge_depth: int = 5,
) -> set[str]:
    """Find short headers and footers repeated on many pages.

    Only lines near a page edge are considered, so recurring body phrases and
    section titles are not accidentally removed.
    """
    if len(page_texts) < 2:
        return set()

    page_candidates: list[set[str]] = []
    for text in page_texts:
        lines = text.splitlines()
        nonempty = _nonempty_line_indices(text)
        edge_indices = nonempty[:edge_depth] + nonempty[-edge_depth:]
        candidates = {
            _normalise_edge_line(lines[i])
            for i in edge_indices
            if 2 < len(_normalise_edge_line(lines[i])) <= 160
        }
        page_candidates.append(candidates)

    counts = Counter(candidate for page in page_candidates for candidate in page)
    threshold = max(2, math.ceil(len(page_texts) * 0.25))
    return {line for line, count in counts.items() if count >= threshold}


def clean_page_text(
    text: str,
    page_number: int,
    repeated_edge_lines: set[str],
    *,
    edge_depth: int = 5,
) -> str:
    """Remove page furniture while preserving Markdown structure."""
    lines = text.splitlines()
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    edge_indices = set(nonempty[:edge_depth] + nonempty[-edge_depth:])
    last_indices = set(nonempty[-3:])
    cleaned: list[str] = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        normalised = _normalise_edge_line(line)

        if i in edge_indices and normalised in repeated_edge_lines:
            continue

        page_match = _PAGE_NUMBER.fullmatch(normalised)
        if (
            i in last_indices
            and page_match
            and int(page_match.group(1)) == page_number
        ):
            continue

        cleaned.append(line.rstrip())

    result = "\n".join(cleaned).strip()
    return re.sub(r"\n{4,}", "\n\n\n", result)


def _portable_asset_links(
    text: str,
    asset_dir: Path,
    output_path: Path,
) -> str:
    """Replace converter-emitted absolute image paths with relative links."""
    relative = asset_dir.relative_to(output_path.parent).as_posix()
    absolute_prefix = asset_dir.resolve().as_posix().rstrip("/") + "/"
    return text.replace(absolute_prefix, relative.rstrip("/") + "/")


def _safe_asset_directory_name(stem: str) -> str:
    """Return a stable directory name that PyMuPDF4LLM will not rewrite.

    PyMuPDF4LLM 0.3.4 replaces spaces in its Markdown path with underscores
    and then mistakenly uses that rewritten path for saving. Supplying an
    already-safe directory avoids the mismatch while retaining Unicode names.
    """
    safe = "".join(
        char if char.isalnum() or char in "._-" else "_"
        for char in stem
    )
    safe = re.sub(r"_+", "_", safe).strip("._")
    return safe or "document"


def _normalise_document_headings(text: str) -> str:
    """Ensure the inferred paper title is H1, not a template-dependent H2."""
    lines = text.splitlines()
    heading_indices = [
        i
        for i, line in enumerate(lines)
        if re.match(r"^#{1,6}\s+\S", line.strip())
    ]
    if not heading_indices:
        return text

    title_index = heading_indices[0]
    title_text = re.sub(r"^#{1,6}\s+", "", lines[title_index].strip())
    title_text = re.sub(r"^\*\*(.+)\*\*$", r"\1", title_text).strip()
    lines[title_index] = f"# {title_text}"

    # Some paper templates give the author row the same font size as section
    # headings. Demote pre-abstract headings so they do not pollute the TOC.
    for i in heading_indices[1:]:
        heading_text = re.sub(r"^#{1,6}\s+", "", lines[i].strip())
        plain = re.sub(r"[*_`]", "", heading_text).strip()
        if re.fullmatch(r"(?:\d+(?:\.\d+)*\s+)?abstract", plain, re.IGNORECASE):
            lines[i] = f"## {plain}"
            break
        lines[i] = heading_text

    for i in heading_indices:
        match = re.match(r"^(#{1,6}\s+)(.+)$", lines[i].strip())
        if not match:
            continue
        content = re.sub(r"^\*\*(.+)\*\*$", r"\1", match.group(2)).strip()
        lines[i] = match.group(1) + content

    return "\n".join(lines)


def _first_heading(text: str, fallback: str) -> str:
    match = re.search(r"(?m)^#\s+(.+?)\s*$", text)
    return match.group(1).strip() if match else fallback


def pdf_to_markdown(
    pdf_path: Path,
    output_path: Path,
    *,
    write_images: bool = True,
    dpi: int = 160,
    show_progress: bool = False,
) -> tuple[int, str, int, list[str]]:
    """Convert one PDF and return page, title, image, and warning metadata."""
    backend, pymupdf = _load_backend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    asset_dir = (
        output_path.parent
        / "assets"
        / _safe_asset_directory_name(output_path.stem)
    )
    if write_images:
        asset_dir.mkdir(parents=True, exist_ok=True)

    display_errors = pymupdf.TOOLS.mupdf_display_errors()
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_warnings()  # clear diagnostics from earlier documents
    try:
        chunks = backend.to_markdown(
            str(pdf_path),
            page_chunks=True,
            page_separators=False,
            write_images=write_images,
            image_path=str(asset_dir.resolve()) if write_images else "",
            image_format="png",
            image_size_limit=0.03,
            dpi=dpi,
            table_strategy="lines_strict",
            show_progress=show_progress,
        )
    except Exception as exc:
        warnings = _deduplicate_mupdf_warnings(
            pymupdf.TOOLS.mupdf_warnings()
        )
        if warnings:
            raise RuntimeError(f"{exc}; MuPDF: {'; '.join(warnings)}") from exc
        raise
    else:
        warnings = _deduplicate_mupdf_warnings(
            pymupdf.TOOLS.mupdf_warnings()
        )
    finally:
        pymupdf.TOOLS.mupdf_display_errors(display_errors)

    if not isinstance(chunks, list):
        raise RuntimeError("PDF backend returned an unexpected result")

    page_texts = [str(chunk.get("text", "")) for chunk in chunks]
    repeated = detect_repeated_edge_lines(page_texts)
    cleaned_pages = [
        clean_page_text(text, page_number=i + 1, repeated_edge_lines=repeated)
        for i, text in enumerate(page_texts)
    ]
    markdown = "\n\n".join(page for page in cleaned_pages if page).strip() + "\n"
    markdown = _normalise_document_headings(markdown)
    if write_images:
        markdown = _portable_asset_links(markdown, asset_dir, output_path)

    output_path.write_text(markdown, encoding="utf-8")
    title = _first_heading(markdown, pdf_path.stem)
    image_count = len(re.findall(r"!\[[^\]]*\]\([^)]+\.png\)", markdown))
    return len(chunks), title, image_count, warnings


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert academic PDFs to layout-aware Markdown.",
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        type=Path,
        help="PDF files to convert (default: every PDF under papers/)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Markdown output directory (default: papers_md)",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Do not extract figures or equation images",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Extracted image resolution (default: 160)",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Show page-level conversion progress",
    )
    args = parser.parse_args(argv)
    if args.dpi < 72 or args.dpi > 600:
        parser.error("--dpi must be between 72 and 600")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    pdf_files = args.pdfs or sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found. Pass PDF paths or add files under papers/.")
        return 1

    missing = [path for path in pdf_files if not path.is_file()]
    if missing:
        for path in missing:
            print(f"Missing PDF: {path}", file=sys.stderr)
        return 2

    print(f"Converting {len(pdf_files)} PDF file(s)")
    success = 0
    failed: list[tuple[Path, str]] = []
    for i, pdf_path in enumerate(pdf_files, start=1):
        output_path = args.output_dir / f"{pdf_path.stem}.md"
        try:
            pages, title, images, warnings = pdf_to_markdown(
                pdf_path,
                output_path,
                write_images=not args.no_images,
                dpi=args.dpi,
                show_progress=args.progress,
            )
            print(
                f"[{i:2d}/{len(pdf_files)}] OK {title[:72]} "
                f"({pages} pages, {images} images)"
            )
            if warnings:
                print(
                    f"           WARN source PDF: {'; '.join(warnings)}",
                    file=sys.stderr,
                )
            success += 1
        except Exception as exc:
            print(f"[{i:2d}/{len(pdf_files)}] FAIL {pdf_path.name}: {exc}")
            failed.append((pdf_path, str(exc)))

    print(f"Done: {success}/{len(pdf_files)} converted")
    if failed:
        for path, error in failed:
            print(f"  - {path.name}: {error}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
