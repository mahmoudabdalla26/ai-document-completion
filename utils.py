from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence


PLACEHOLDER_PATTERNS = (
    r"^\s*$",
    r"^(x|X){3,}$",
    r"^(tbd|to be decided|to be determined)$",
    r"^(n/?a|na)$",
    r"^\.+$",
    r"^\-+$",
    r"^\_+$",
    r"^\[.*\]$",
)

INLINE_PLACEHOLDER_PATTERNS = (
    r"\b(x|X){3,}\b",
    r"\b(tbd|to be decided|to be determined|placeholder|insert here)\b",
    r"\b(xx/xx/\d{2,4})\b",
    r"\b[nN]/?[aA]\b",
    r"_{3,}",
    r"\.{3,}",
    r"\[[^\]]*(insert|complete|fill|placeholder)[^\]]*\]",
)

SECTION_INTENT_RULES = (
    {
        "intent": "scope_summary",
        "patterns": ("summary", "scope", "works", "overview", "description"),
        "instruction": "Summarize the scope of works, major inclusions, and key deliverables in quotation language.",
        "keywords": ("scope", "works", "deliverables", "construction", "repair", "installation", "demolition"),
    },
    {
        "intent": "pricing",
        "patterns": ("pricing", "price", "cost", "breakdown", "total", "commercial"),
        "instruction": "Capture pricing, commercial breakdown, allowances, totals, and cost-related qualifications only if explicit amounts exist in context.",
        "keywords": ("pricing", "cost", "allowance", "provisional", "total", "gst", "rate", "sum"),
    },
    {
        "intent": "general_notes",
        "patterns": ("general note", "note", "assumption", "clarification", "qualification"),
        "instruction": "List assumptions, clarifications, project conditions, and contractual notes relevant to the quotation.",
        "keywords": ("note", "assumption", "condition", "variation", "qualification", "access", "client"),
    },
    {
        "intent": "access_and_safety",
        "patterns": ("access", "safety", "whs", "site", "protection", "scaffold"),
        "instruction": "Describe site access, safety setup, protections, temporary works, and compliance-related arrangements.",
        "keywords": ("access", "safety", "site", "protection", "scaffold", "barrier", "whs", "pedestrian"),
    },
    {
        "intent": "programme",
        "patterns": ("program", "programme", "timeline", "duration", "schedule", "staging"),
        "instruction": "Describe programme timing, sequencing, or duration assumptions using only explicit schedule context.",
        "keywords": ("program", "schedule", "duration", "week", "timeline", "staging", "completion"),
    },
    {
        "intent": "client_and_project_details",
        "patterns": ("address", "client", "owner", "attention", "project", "property"),
        "instruction": "Fill client, project, address, and addressee details when they are explicitly available in the source context.",
        "keywords": ("address", "client", "owner", "attention", "corporation", "project", "site"),
    },
    {
        "intent": "exclusions",
        "patterns": ("exclusion", "excluded", "not included"),
        "instruction": "State exclusions and out-of-scope items exactly as supported by the context.",
        "keywords": ("exclusion", "excluded", "not included", "outside scope", "omit"),
    },
)


@dataclass
class Section:
    title: str
    content: str
    level: int | None = None
    paragraph_indices: list[int] = field(default_factory=list)
    needs_completion: bool = False
    intent: str = "general_section"
    instruction: str = "Complete the section using only relevant source context."
    keywords: list[str] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        if self.content.strip():
            return f"{self.title}\n{self.content}".strip()
        return self.title.strip()

    @property
    def retrieval_query(self) -> str:
        keywords = ", ".join(self.keywords[:8])
        parts = [self.title.strip(), self.instruction.strip()]
        if keywords:
            parts.append(f"Keywords: {keywords}")
        if self.content.strip() and not self.needs_completion:
            parts.append(self.content.strip())
        return "\n".join(part for part in parts if part)


@dataclass
class TextChunk:
    chunk_id: str
    source: str
    heading: str
    text: str

    @property
    def combined_text(self) -> str:
        if self.heading.strip():
            return f"{self.heading}\n{self.text}".strip()
        return self.text.strip()


@dataclass
class MatchResult:
    chunk: TextChunk
    score: float


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def slugify(value: str, fallback: str = "section") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return cleaned or fallback


def split_paragraphs(text: str) -> list[str]:
    normalized = normalize_whitespace(text)
    if not normalized:
        return []
    return [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]


def is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) > 120:
        return False
    if re.match(r"^\d+(\.\d+)*[\)\.]?\s+\S+", stripped):
        return True
    words = stripped.split()
    if len(words) <= 12 and stripped == stripped.upper() and any(ch.isalpha() for ch in stripped):
        return True
    return False


def looks_like_placeholder(text: str) -> bool:
    candidate = normalize_whitespace(text).lower()
    if not candidate:
        return True
    return any(re.match(pattern, candidate, flags=re.IGNORECASE) for pattern in PLACEHOLDER_PATTERNS)


def contains_placeholder_token(text: str) -> bool:
    candidate = normalize_whitespace(text)
    if not candidate:
        return True
    return any(re.search(pattern, candidate, flags=re.IGNORECASE) for pattern in INLINE_PLACEHOLDER_PATTERNS)


def extract_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9/&\-]{2,}", text.lower())
    stop_words = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "not",
        "only",
        "using",
        "section",
        "quotation",
        "document",
    }
    unique_tokens: list[str] = []
    for token in tokens:
        if token in stop_words or token.isdigit():
            continue
        if token not in unique_tokens:
            unique_tokens.append(token)
    return unique_tokens


def infer_section_intent(title: str, content: str = "") -> tuple[str, str, list[str]]:
    title_lower = normalize_whitespace(title).lower()
    content_lower = normalize_whitespace(content).lower()
    combined = f"{title_lower}\n{content_lower}".strip()

    for rule in SECTION_INTENT_RULES:
        if any(pattern in title_lower for pattern in rule["patterns"]):
            keywords = list(dict.fromkeys([*rule["keywords"], *extract_keywords(title_lower)]))
            return rule["intent"], rule["instruction"], keywords

    for rule in SECTION_INTENT_RULES:
        if any(pattern in combined for pattern in rule["patterns"]):
            keywords = list(dict.fromkeys([*rule["keywords"], *extract_keywords(title_lower)]))
            return rule["intent"], rule["instruction"], keywords

    fallback_keywords = extract_keywords(title_lower)[:10]
    return (
        "general_section",
        "Complete the section with concise, professional quotation content based only on directly relevant context.",
        fallback_keywords,
    )


def section_needs_completion(section: Section) -> bool:
    normalized_content = normalize_whitespace(section.content)
    if not normalized_content.strip():
        return True

    paragraphs = split_paragraphs(normalized_content)
    if not paragraphs:
        return True

    placeholder_count = sum(1 for paragraph in paragraphs if looks_like_placeholder(paragraph))
    if placeholder_count == len(paragraphs):
        return True

    inline_placeholder_count = sum(1 for paragraph in paragraphs if contains_placeholder_token(paragraph))
    if inline_placeholder_count > 0:
        return True

    title_intent, _, _ = infer_section_intent(section.title, normalized_content)
    weak_content = len(normalized_content) < 80
    if weak_content and title_intent in {"scope_summary", "general_notes", "exclusions", "access_and_safety"}:
        return True

    alpha_tokens = re.findall(r"[A-Za-z]{3,}", normalized_content)
    if len(alpha_tokens) < 8 and title_intent != "pricing":
        return True

    return False


def fixed_size_chunks(
    text: str,
    source: str,
    heading: str,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[TextChunk]:
    normalized = normalize_whitespace(text)
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    while start < len(normalized):
        end = min(len(normalized), start + max_chars)
        if end < len(normalized):
            split_point = normalized.rfind(" ", start, end)
            if split_point > start + max_chars // 2:
                end = split_point
        chunk_text = normalized[start:end].strip()
        if chunk_text:
            chunks.append(
                TextChunk(
                    chunk_id=f"{source}-{slugify(heading or 'chunk')}-{index}",
                    source=source,
                    heading=heading,
                    text=chunk_text,
                )
            )
            index += 1
        if end >= len(normalized):
            break
        start = max(0, end - overlap)
    return chunks


def chunk_by_headings(
    sections: Sequence[Section],
    source: str,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for section in sections:
        if not section.content.strip():
            continue
        if len(section.content) <= max_chars:
            chunks.append(
                TextChunk(
                    chunk_id=f"{source}-{slugify(section.title)}",
                    source=source,
                    heading=section.title,
                    text=normalize_whitespace(section.content),
                )
            )
            continue
        chunks.extend(
            fixed_size_chunks(
                text=section.content,
                source=source,
                heading=section.title,
                max_chars=max_chars,
                overlap=overlap,
            )
        )
    return chunks


def ensure_parent_dir(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def join_context(matches: Iterable[MatchResult]) -> str:
    blocks: List[str] = []
    for index, match in enumerate(matches, start=1):
        blocks.append(
            f"[Context {index} | similarity={match.score:.4f} | heading={match.chunk.heading or 'Untitled'}]\n"
            f"{match.chunk.text.strip()}"
        )
    return "\n\n".join(blocks)
