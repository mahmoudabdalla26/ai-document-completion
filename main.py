from __future__ import annotations

import argparse
from pathlib import Path

from docx_processor import extract_docx_sections, load_docx, replace_section_content, save_document
from embedding import EmbeddingService
from generator import GENERATION_FAILED, INSUFFICIENT_CONTEXT, GeminiSectionGenerator
from matcher import rank_similar_chunks
from pdf_processor import build_pdf_chunks
from utils import ensure_parent_dir


def complete_document(
    pdf_path: str,
    docx_path: str,
    output_path: str,
    embedding_model: str = "all-MiniLM-L6-v2",
    gemini_model: str = "gemini-2.5-flash",
    top_k: int = 3,
) -> dict:
    document = load_docx(docx_path)
    docx_sections = extract_docx_sections(document)
    pdf_text, pdf_sections, pdf_chunks = build_pdf_chunks(pdf_path)

    if not pdf_chunks:
        raise ValueError("No usable text chunks were extracted from the PDF.")

    embedder = EmbeddingService(model_name=embedding_model)
    pdf_embeddings = embedder.embed_chunks(pdf_chunks)
    section_embeddings = embedder.embed_texts(section.retrieval_query for section in docx_sections)

    generator = GeminiSectionGenerator(model_name=gemini_model)

    completed_sections = []
    skipped_sections = []

    for section, section_embedding in zip(docx_sections, section_embeddings):
        if not section.needs_completion:
            continue

        print(
            f"[Pipeline] filling section='{section.title}' intent='{section.intent}' "
            f"keywords={section.keywords[:6]}"
        )

        matches = rank_similar_chunks(
            section=section,
            section_embedding=section_embedding,
            pdf_chunks=pdf_chunks,
            pdf_embeddings=pdf_embeddings,
            top_k=top_k,
        )
        generated_text = generator.generate_section(section=section, matches=matches)
        if generated_text in {GENERATION_FAILED, INSUFFICIENT_CONTEXT}:
            skipped_sections.append(section.title)
            continue

        replace_section_content(document, section, generated_text)
        completed_sections.append(section.title)

    output_target = ensure_parent_dir(output_path)
    save_document(document, output_target)

    return {
        "pdf_sections": len(pdf_sections),
        "pdf_chunks": len(pdf_chunks),
        "docx_sections": len(docx_sections),
        "completed_sections": completed_sections,
        "skipped_sections": skipped_sections,
        "output_path": str(output_target.resolve()),
        "source_pdf": str(Path(pdf_path).resolve()),
        "source_docx": str(Path(docx_path).resolve()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Complete missing DOCX sections from a PDF source document.")
    parser.add_argument("--pdf", required=True, help="Path to the specification or tender PDF")
    parser.add_argument("--docx", required=True, help="Path to the quotation template DOCX")
    parser.add_argument("--output", required=True, help="Path for the completed DOCX output")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--gemini-model", default="gemini-2.5-flash")
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    result = complete_document(
        pdf_path=args.pdf,
        docx_path=args.docx,
        output_path=args.output,
        embedding_model=args.embedding_model,
        gemini_model=args.gemini_model,
        top_k=args.top_k,
    )

    print("Processing complete.")
    print(f"Completed sections: {len(result['completed_sections'])}")
    print(f"Skipped sections: {len(result['skipped_sections'])}")
    print(f"Output file: {result['output_path']}")


if __name__ == "__main__":
    main()
