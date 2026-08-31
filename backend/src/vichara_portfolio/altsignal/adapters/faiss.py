from __future__ import annotations

from pathlib import Path
from typing import Protocol, cast

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from vichara_portfolio.altsignal.briefing import RetrievedRegulation
from vichara_portfolio.altsignal.domain import RegulatoryDocument

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingModel(Protocol):
    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray: ...

    def get_embedding_dimension(self) -> int | None: ...


class FaissRegulationRetriever:
    """In-memory cosine retrieval for the small per-snapshot regulatory corpus."""

    version = f"faiss-cosine/{EMBEDDING_MODEL}"

    def __init__(
        self,
        *,
        model: EmbeddingModel | None = None,
        cache_folder: Path | None = None,
        version: str | None = None,
    ) -> None:
        self._model = model
        self._cache_folder = cache_folder
        model_version = getattr(model, "version", EMBEDDING_MODEL)
        self.version = version or f"faiss-cosine/{model_version}"

    def search(
        self,
        *,
        query: str,
        documents: tuple[RegulatoryDocument, ...],
        top_k: int,
    ) -> tuple[RetrievedRegulation, ...]:
        if not documents:
            return ()
        model, dimension = self._ensure_model()
        texts = [_retrieval_text(document) for document in documents]
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        scores, indices = index.search(query_embedding, min(top_k, len(documents)))
        return tuple(
            RetrievedRegulation(
                document=documents[int(document_index)],
                score=float(score),
                text=texts[int(document_index)],
            )
            for score, document_index in zip(scores[0], indices[0], strict=True)
            if document_index >= 0
        )

    def _ensure_model(self) -> tuple[EmbeddingModel, int]:
        if self._model is None:
            self._model = cast(
                "EmbeddingModel",
                SentenceTransformer(
                    EMBEDDING_MODEL,
                    cache_folder=(
                        str(self._cache_folder) if self._cache_folder is not None else None
                    ),
                ),
            )
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise ValueError("Embedding model did not report its vector dimension")
        return self._model, dimension


def _retrieval_text(document: RegulatoryDocument) -> str:
    """Build bounded embedding/evidence text from metadata and fetched body content."""
    parts = [document.title, document.abstract, document.text]
    # Keep the per-document prompt bounded while retaining substantially more than
    # the Federal Register abstract when a raw body is available.
    return "\n".join(part.strip() for part in parts if part.strip())[:12_000]
