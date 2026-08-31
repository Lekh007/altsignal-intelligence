from datetime import UTC, date, datetime

import numpy as np

from vichara_portfolio.altsignal.adapters.faiss import FaissRegulationRetriever
from vichara_portfolio.altsignal.domain import RegulatoryDocument
from vichara_portfolio.shared.provenance import SourceRef


class KeywordEmbeddingModel:
    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([1.0, 0.0] if "ai" in lowered else [0.0, 1.0])
        return np.asarray(vectors, dtype="float32")

    def get_embedding_dimension(self) -> int:
        return 2


def test_faiss_retriever_returns_semantically_closest_regulation() -> None:
    retriever = FaissRegulationRetriever(model=KeywordEmbeddingModel())

    results = retriever.search(
        query="AI procurement",
        documents=(
            _document("ai-rule", "AI procurement reporting"),
            _document("climate", "Climate"),
        ),
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].document.document_id == "ai-rule"
    assert results[0].score == 1.0
    assert "AI procurement" in results[0].text


def test_faiss_retriever_indexes_fetched_body_text() -> None:
    retriever = FaissRegulationRetriever(model=KeywordEmbeddingModel())
    document = _document("body", "Generic abstract")
    document = RegulatoryDocument(**{**document.__dict__, "text": "AI body requirement"})

    results = retriever.search(query="AI procurement", documents=(document,), top_k=1)

    assert results[0].document.document_id == "body"
    assert "AI body requirement" in results[0].text


def _document(document_id: str, abstract: str) -> RegulatoryDocument:
    source = SourceRef(
        source_name="federal_register",
        source_url=f"https://federalregister.gov/d/{document_id}",
        retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
    )
    return RegulatoryDocument(
        document_id=document_id,
        title=document_id,
        published_on=date(2026, 8, 1),
        abstract=abstract,
        text_url=None,
        html_url=source.source_url,
        pdf_url=None,
        source=source,
    )
