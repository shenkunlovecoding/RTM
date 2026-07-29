#!/usr/bin/env python3
"""Extract abstracts and metadata from converted papers for summarization."""
import re
from pathlib import Path

MD_DIR = Path("papers_md")
OUTPUT = Path("papers_md/_extracts.txt")


def extract_front_matter(text, filename):
    """Extract title, authors, abstract from a paper's markdown."""
    # Support both the legacy converter and layout-aware Markdown.
    text = re.sub(r"## Page \d+\n", "", text)

    lines = text.strip().split("\n")
    title = filename
    authors = ""
    in_abstract = False
    abstract_lines = []
    body_lines = []
    found_abstract_end = False
    title_line = None
    abstract_line = None

    for i, line in enumerate(lines):
        if title_line is None and re.match(r"^#{1,6}\s+\S", line.strip()):
            title = re.sub(r"^#{1,6}\s+", "", line.strip())
            title = re.sub(r"[*_`]", "", title).strip()
            title_line = i
        heading = re.sub(r"^#{1,6}\s*", "", line.strip())
        heading = re.sub(r"[*_`]", "", heading).strip()
        if abstract_line is None and re.fullmatch(
            r"(?:\d+(?:\.\d+)*\s+)?abstract",
            heading,
            re.IGNORECASE,
        ):
            abstract_line = i

    # PyMuPDF's academic layout output usually bolds author names. Restrict
    # this extraction to the title-to-abstract region to avoid body emphasis.
    if title_line is not None and abstract_line is not None:
        author_region = "\n".join(lines[title_line + 1 : abstract_line])
        names = [
            re.sub(r"\s+", " ", name).strip()
            for name in re.findall(r"\*\*([^*\n]+)\*\*", author_region)
        ]
        names = [
            name
            for name in names
            if name
            and not re.match(
                r"^(authors?|pages?|source|published)",
                name,
                re.IGNORECASE,
            )
        ]
        authors = "; ".join(dict.fromkeys(names))

    for i, line in enumerate(lines):
        stripped = line.strip()
        heading = re.sub(r"^#{1,6}\s*", "", stripped)
        heading = re.sub(r"[*_`]", "", heading).strip()

        if stripped in ("---", "") or stripped.startswith("**Pages:**") or stripped.startswith("**Source:**"):
            continue
        if stripped.startswith("**Authors:**"):
            authors = stripped.replace("**Authors:**", "").strip()
            continue

        if re.fullmatch(
            r"(?:\d+(?:\.\d+)*\s+)?abstract",
            heading,
            re.IGNORECASE,
        ):
            in_abstract = True
            continue
        if in_abstract and not found_abstract_end:
            if re.fullmatch(
                r"(?:1(?:\.0)?\s+)?introduction",
                heading,
                re.IGNORECASE,
            ):
                found_abstract_end = True
                in_abstract = False
                continue
            if stripped:
                abstract_lines.append(stripped)
            continue

        if found_abstract_end and len(body_lines) < 15:
            if stripped:
                body_lines.append(stripped)

    abstract = " ".join(abstract_lines)[:2000]
    first_para = " ".join(body_lines)[:1000]

    return title, authors, abstract, first_para


def main():
    md_files = sorted(MD_DIR.glob("*.md"))
    md_files = [f for f in md_files if not f.name.startswith("_")]

    extracts = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        title, authors, abstract, intro = extract_front_matter(text, md_path.stem)

        extracts.append({
            "file": md_path.name,
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "intro_snippet": intro,
        })

    # Write extracts
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for i, e in enumerate(extracts, 1):
            f.write(f"{'='*60}\n")
            f.write(f"[{i}] {e['file']}\n")
            f.write(f"TITLE: {e['title']}\n")
            f.write(f"AUTHORS: {e['authors']}\n")
            f.write(f"ABSTRACT: {e['abstract']}\n")
            f.write(f"INTRO: {e['intro_snippet']}\n\n")

    print(f"Extracted front matter from {len(extracts)} papers → {OUTPUT}")


if __name__ == "__main__":
    main()
