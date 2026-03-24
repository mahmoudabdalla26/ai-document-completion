from __future__ import annotations

from pathlib import Path

import pdfplumber

from utils import Section, chunk_by_headings, fixed_size_chunks, is_heading_line, normalize_whitespace


def extract_pdf_text(pdf_path: str | Path) -> str:
    pages: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text)
    return normalize_whitespace("\n\n".join(pages))


def split_pdf_into_sections(pdf_text: str) -> list[Section]:
    lines = [line.strip() for line in pdf_text.splitlines()]
    sections: list[Section] = []
    current_title = "Introduction"
    current_lines: list[str] = []

    for line in lines:
        if not line:
            if current_lines and current_lines[-1] != "":
                current_lines.append("")
            continue
        if is_heading_line(line):
            if current_lines:
                sections.append(
                    Section(
                        title=current_title,
                        content=normalize_whitespace("\n".join(current_lines)),
                    )
                )
                current_lines = []
            current_title = line
            continue
        current_lines.append(line)

    if current_lines:
        sections.append(
            Section(
                title=current_title,
                content=normalize_whitespace("\n".join(current_lines)),
            )
        )

    meaningful_sections = [section for section in sections if section.content.strip()]
    if meaningful_sections:
        return meaningful_sections

    return [Section(title="Document", content=pdf_text)]


def build_pdf_chunks(
    pdf_path: str | Path,
    max_chars: int = 1200,
    overlap: int = 150,
) -> tuple[str, list[Section], list]:
    pdf_text = extract_pdf_text(pdf_path)
    sections = split_pdf_into_sections(pdf_text)
    chunks = chunk_by_headings(sections, source="pdf", max_chars=max_chars, overlap=overlap)
    if chunks:
        return pdf_text, sections, chunks

    fallback_chunks = fixed_size_chunks(
        text=pdf_text,
        source="pdf",
        heading="Document",
        max_chars=max_chars,
        overlap=overlap,
    )
    return pdf_text, sections, fallback_chunks
