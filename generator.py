from __future__ import annotations

import logging
import os
from typing import Sequence

from google import genai
from google.genai import types

from utils import MatchResult, Section, join_context


logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-2.5-pro"
GENERATION_FAILED = "GENERATION_FAILED"
INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"

SYSTEM_INSTRUCTION = """
You complete missing sections in a business document.
Use only the supplied source context.
Never use outside knowledge, assumptions, or guessed facts.
If the context is insufficient, return exactly: INSUFFICIENT_CONTEXT
Do not mention that you are an AI model.
Do not invent facts, numbers, certifications, timelines, or scope not present in the context.
Keep the response concise, professional, and suitable for a quotation or proposal template.
""".strip()


class GeminiSectionGenerator:
    def __init__(self, model_name: str = DEFAULT_MODEL, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "Missing Gemini API key. Set GEMINI_API_KEY in the environment before running generation."
            )

        self.primary_model = (model_name or DEFAULT_MODEL).strip()
        self.fallback_model = FALLBACK_MODEL
        self.client = genai.Client(api_key=self.api_key)
        self.generation_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            top_p=0.8,
            top_k=20,
            candidate_count=1,
            max_output_tokens=2048,
        )

    def build_prompt(self, section: Section, matches: Sequence[MatchResult]) -> str:
        context = self._build_merged_context(matches)
        best_score = max((match.score for match in matches), default=0.0)
        return f"""
Task:
Write a complete professional section for a construction quotation.

Section title:
{section.title}

Section intent:
{section.intent}

Section objective:
{section.instruction}

Existing section content:
{section.content or "[EMPTY]"}

Retrieved source context:
{context or "[NO CONTEXT PROVIDED]"}

Retrieval confidence:
Best combined retrieval score = {best_score:.4f}

Strict rules:
1. Use only facts explicitly present in the retrieved source context.
2. Complete the section fully and directly. Do not write notes about the task or the context.
3. Write for the section objective above. If the section is a summary/scope section, synthesize scope items into coherent quotation wording. If it is notes/clarifications, write notes only. If it is pricing-related, include pricing text only when explicit pricing exists in context.
4. Do not add assumptions, inferred project details, pricing, scope, dates, or technical claims that are not stated.
5. Ignore irrelevant context and use only the parts that materially support this section.
6. Match the tone of a professional construction quotation or proposal.
7. If the context is weak, partial, unrelated, or does not answer the section objective, return exactly: {INSUFFICIENT_CONTEXT}
8. Return only the final section text with no preamble or explanation.
""".strip()

    def generate_section(self, section: Section, matches: Sequence[MatchResult]) -> str:
        print(
            f"[Gemini] section='{section.title}' retrieved_chunks={len(matches)} "
            f"models=[{self.primary_model}, {self.fallback_model}]"
        )
        for match in matches:
            preview = match.chunk.text.replace("\n", " ")[:160].strip()
            print(
                f"[Gemini] retrieved heading='{match.chunk.heading or match.chunk.chunk_id}' "
                f"score={match.score:.4f} preview='{preview}'"
            )

        if not matches:
            logger.warning("No retrieval context found for section '%s'.", section.title)
            return INSUFFICIENT_CONTEXT

        best_score = max((match.score for match in matches), default=0.0)
        if best_score < 0.20:
            logger.warning(
                "Retrieval confidence too low for section '%s' (best score %.4f).",
                section.title,
                best_score,
            )
            return INSUFFICIENT_CONTEXT

        prompt = self.build_prompt(section, matches)

        for model_name in self._model_sequence():
            print(f"[Gemini] trying model='{model_name}' for section='{section.title}'")
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=self.generation_config,
                )
                text = self._extract_response_text(response)
                if not text:
                    logger.warning(
                        "Empty Gemini response for section '%s' using model '%s'.",
                        section.title,
                        model_name,
                    )
                    return INSUFFICIENT_CONTEXT

                if text == INSUFFICIENT_CONTEXT:
                    return INSUFFICIENT_CONTEXT

                print(f"[Gemini] success model='{model_name}' section='{section.title}'")
                return text
            except Exception as exc:
                self._log_generation_error(section_name=section.title, model_name=model_name, error=exc)
                continue

        return GENERATION_FAILED

    def _build_merged_context(self, matches: Sequence[MatchResult]) -> str:
        merged_blocks: list[str] = []
        seen_signatures: set[str] = set()

        for index, match in enumerate(matches, start=1):
            signature = self._normalize_text(match.chunk.text)
            if not signature or signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            merged_blocks.append(
                f"[Context {index} | score={match.score:.4f} | heading={match.chunk.heading or 'Untitled'}]\n"
                f"{match.chunk.text.strip()}"
            )

        return "\n\n".join(merged_blocks)

    def _normalize_text(self, text: str) -> str:
        return " ".join(text.lower().split())[:260]

    def list_available_models(self, limit: int = 20) -> list[str]:
        models: list[str] = []
        try:
            for index, model in enumerate(self.client.models.list(), start=1):
                model_name = getattr(model, "name", "") or getattr(model, "display_name", "")
                if model_name:
                    models.append(model_name)
                if index >= limit:
                    break
            print(f"[Gemini] available models: {models}")
        except Exception as exc:
            logger.warning("Failed to list Gemini models: %s", exc)
            print(f"[Gemini] failed to list available models: {exc}")
        return models

    def _model_sequence(self) -> list[str]:
        if self.primary_model == self.fallback_model:
            return [self.primary_model]
        return [self.primary_model, self.fallback_model]

    def _extract_response_text(self, response: object) -> str:
        text = getattr(response, "text", "") or ""
        cleaned = text.strip()
        if not cleaned:
            return ""
        if cleaned == INSUFFICIENT_CONTEXT:
            return INSUFFICIENT_CONTEXT
        return cleaned

    def _log_generation_error(self, section_name: str, model_name: str, error: Exception) -> None:
        message = str(error).strip() or error.__class__.__name__
        lowered = message.lower()

        if "api key" in lowered or "unauthorized" in lowered or "authentication" in lowered or "permission" in lowered:
            readable = "Gemini API authentication failed. Check that GEMINI_API_KEY exists and is valid."
        elif "404" in lowered or "not found" in lowered or "unknown model" in lowered:
            readable = f"Gemini model '{model_name}' was not found or is unavailable."
        else:
            readable = f"Gemini generation failed with model '{model_name}': {message}"

        logger.error("Section '%s': %s", section_name, readable)
        print(f"[Gemini] error section='{section_name}' model='{model_name}' -> {readable}")
