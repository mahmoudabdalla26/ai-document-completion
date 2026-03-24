from __future__ import annotations

from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

from utils import TextChunk


class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.empty((0, 0), dtype=np.float32)
        embeddings = self.model.encode(text_list, convert_to_numpy=True, normalize_embeddings=False)
        return embeddings.astype(np.float32)

    def embed_chunks(self, chunks: list[TextChunk]) -> np.ndarray:
        return self.embed_texts(chunk.combined_text for chunk in chunks)
