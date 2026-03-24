from __future__ import annotations

from typing import Sequence

import numpy as np

from utils import MatchResult, Section, TextChunk, extract_keywords


MIN_COMBINED_SCORE = 0.30
DEFAULT_TOP_K = 5
INTENT_KEYWORD_BOOSTS = {
    "scope_summary": {"scope", "works", "construction", "repair", "installation", "demolition"},
    "pricing": {"pricing", "cost", "allowance", "provisional", "total", "gst", "rate"},
    "general_notes": {"notes", "assumption", "condition", "qualification", "variation"},
    "access_and_safety": {"access", "safety", "site", "scaffold", "protection", "barrier", "whs"},
    "client_and_project_details": {"address", "owner", "attention", "client", "project", "site"},
    "exclusions": {"exclusion", "excluded", "not", "included", "outside", "scope"},
}


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    numerator = float(np.dot(vector_a, vector_b))
    denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def rank_similar_chunks(
    section: Section,
    section_embedding: np.ndarray,
    pdf_chunks: Sequence[TextChunk],
    pdf_embeddings: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
) -> list[MatchResult]:
    scored_results: list[MatchResult] = []
    section_keywords = set(extract_keywords(section.title))
    section_keywords.update(section.keywords)
    boosted_keywords = set(INTENT_KEYWORD_BOOSTS.get(section.intent, set()))
    section_keywords.update(boosted_keywords)

    print(f"[Matcher] section='{section.title}' intent='{section.intent}' requested_top_k={top_k}")
    print(f"[Matcher] keywords={sorted(section_keywords)}")

    for chunk, chunk_embedding in zip(pdf_chunks, pdf_embeddings):
        semantic_score = cosine_similarity(section_embedding, chunk_embedding)
        keyword_score = keyword_overlap_score(section_keywords, chunk)
        heading_score = heading_relevance_score(section, chunk)
        boost_score = intent_keyword_boost_score(section.intent, chunk)
        score = (
            (semantic_score * 0.55)
            + (keyword_score * 0.20)
            + (heading_score * 0.10)
            + (boost_score * 0.15)
        )
        scored_results.append(MatchResult(chunk=chunk, score=score))

    scored_results.sort(key=lambda item: item.score, reverse=True)

    print("[Matcher] raw top candidates:")
    for result in scored_results[: max(top_k, 8)]:
        print(
            f"[Matcher] candidate chunk='{result.chunk.heading or result.chunk.chunk_id}' "
            f"score={result.score:.4f}"
        )

    filtered_results = [result for result in scored_results if result.score >= MIN_COMBINED_SCORE]
    if not filtered_results:
        filtered_results = scored_results[: min(2, len(scored_results))]

    selected_results = deduplicate_matches(filtered_results, limit=top_k)

    print("[Matcher] selected chunks:")
    for result in selected_results:
        preview = result.chunk.text.replace("\n", " ")[:140].strip()
        print(
            f"[Matcher] selected chunk='{result.chunk.heading or result.chunk.chunk_id}' "
            f"score={result.score:.4f} preview='{preview}'"
        )

    return selected_results


def keyword_overlap_score(section_keywords: set[str], chunk: TextChunk) -> float:
    if not section_keywords:
        return 0.0

    chunk_keywords = set(extract_keywords(chunk.heading))
    chunk_keywords.update(extract_keywords(chunk.text))
    if not chunk_keywords:
        return 0.0

    overlap = section_keywords & chunk_keywords
    if not overlap:
        return 0.0

    return min(1.0, len(overlap) / max(4, min(len(section_keywords), len(chunk_keywords))))


def heading_relevance_score(section: Section, chunk: TextChunk) -> float:
    heading_keywords = set(extract_keywords(chunk.heading))
    if not heading_keywords:
        return 0.0

    section_title_keywords = set(extract_keywords(section.title))
    exact_overlap = section_title_keywords & heading_keywords
    if exact_overlap:
        return 1.0

    intent_keyword_overlap = set(section.keywords) & heading_keywords
    if intent_keyword_overlap:
        return 0.6

    return 0.0


def intent_keyword_boost_score(section_intent: str, chunk: TextChunk) -> float:
    boosted_keywords = INTENT_KEYWORD_BOOSTS.get(section_intent, set())
    if not boosted_keywords:
        return 0.0

    chunk_keywords = set(extract_keywords(chunk.heading))
    chunk_keywords.update(extract_keywords(chunk.text))
    overlap = boosted_keywords & chunk_keywords
    if not overlap:
        return 0.0

    return min(1.0, len(overlap) / max(3, len(boosted_keywords) // 2))


def deduplicate_matches(matches: Sequence[MatchResult], limit: int) -> list[MatchResult]:
    selected: list[MatchResult] = []
    seen_signatures: set[str] = set()

    for match in matches:
        signature = normalize_chunk_signature(match.chunk)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        selected.append(match)
        if len(selected) >= limit:
            break

    return selected


def normalize_chunk_signature(chunk: TextChunk) -> str:
    text = " ".join(chunk.text.lower().split())
    return text[:220]
