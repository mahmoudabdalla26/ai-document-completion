from __future__ import annotations

from pathlib import Path

from docx import Document

from utils import Section, infer_section_intent, normalize_whitespace, section_needs_completion


def load_docx(docx_path: str | Path) -> Document:
    return Document(str(docx_path))


def extract_docx_sections(document: Document) -> list[Section]:
    sections: list[Section] = []
    current_title = "Document Overview"
    current_level: int | None = None
    current_content: list[str] = []
    current_paragraph_indices: list[int] = []

    for paragraph_index, paragraph in enumerate(document.paragraphs):
        text = paragraph.text.strip()
        style_name = paragraph.style.name if paragraph.style else ""

        if style_name.startswith("Heading"):
            if current_title or current_content:
                section = Section(
                    title=current_title,
                    content=normalize_whitespace("\n".join(current_content)),
                    level=current_level,
                    paragraph_indices=current_paragraph_indices.copy(),
                )
                section.intent, section.instruction, section.keywords = infer_section_intent(
                    section.title,
                    section.content,
                )
                section.needs_completion = section_needs_completion(section)
                sections.append(section)

            level = None
            try:
                level = int(style_name.replace("Heading", "").strip())
            except ValueError:
                level = None

            current_title = text or "Untitled Section"
            current_level = level
            current_content = []
            current_paragraph_indices = []
            continue

        if text:
            current_content.append(text)
            current_paragraph_indices.append(paragraph_index)

    if current_title or current_content:
        section = Section(
            title=current_title,
            content=normalize_whitespace("\n".join(current_content)),
            level=current_level,
            paragraph_indices=current_paragraph_indices.copy(),
        )
        section.intent, section.instruction, section.keywords = infer_section_intent(
            section.title,
            section.content,
        )
        section.needs_completion = section_needs_completion(section)
        sections.append(section)

    return sections


def replace_section_content(document: Document, section: Section, new_content: str) -> None:
    cleaned = normalize_whitespace(new_content)
    paragraphs = [part.strip() for part in cleaned.split("\n") if part.strip()]

    if section.paragraph_indices:
        first_index = section.paragraph_indices[0]
        document.paragraphs[first_index].text = paragraphs[0] if paragraphs else ""

        for offset, paragraph_index in enumerate(section.paragraph_indices[1:], start=1):
            document.paragraphs[paragraph_index].text = paragraphs[offset] if offset < len(paragraphs) else ""

        if len(paragraphs) > len(section.paragraph_indices):
            anchor_index = section.paragraph_indices[-1]
            insert_paragraphs_after_index(document, anchor_index, paragraphs[len(section.paragraph_indices):])
        return

    insert_after_heading(document, section.title, paragraphs)


def insert_after_heading(document: Document, heading_text: str, paragraphs: list[str]) -> None:
    if not paragraphs:
        return

    for index, paragraph in enumerate(document.paragraphs):
        if paragraph.text.strip() != heading_text.strip():
            continue
        insert_paragraphs_after_index(document, index, paragraphs)
        break


def insert_paragraphs_after_index(document: Document, index: int, paragraphs: list[str]) -> None:
    previous_element = document.paragraphs[index]._p
    for content in paragraphs:
        new_paragraph = document.add_paragraph(content)
        previous_element.addnext(new_paragraph._p)
        previous_element = new_paragraph._p


def save_document(document: Document, output_path: str | Path) -> None:
    document.save(str(output_path))
