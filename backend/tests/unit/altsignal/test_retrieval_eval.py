from datetime import UTC, date, datetime

import pytest

from vichara_portfolio.altsignal.adapters.faiss import FaissRegulationRetriever
from vichara_portfolio.altsignal.adapters.fixture import HashEmbeddingModel
from vichara_portfolio.altsignal.domain import RegulatoryDocument
from vichara_portfolio.altsignal.retrieval_eval import evaluate_retrieval
from vichara_portfolio.shared.provenance import SourceRef


def test_retrieval_evaluation_reports_recall_and_mrr() -> None:
    retriever = FaissRegulationRetriever(model=HashEmbeddingModel())
    report = evaluate_retrieval(
        retriever,
        documents=(
            _document("ai", "AI procurement reporting"),
            _document("contract", "Federal contracting guidance"),
        ),
        cases=(
            _Case("AI procurement reporting", ("ai",)),
            _Case("federal contracting guidance", ("contract",)),
        ),
        top_k=2,
    )

    assert report["case_count"] == 2
    assert report["document_count"] == 2
    assert report["recall_at_k"] == 1.0
    assert report["mrr"] == 1.0
    assert all(case["recall_at_k"] == 1.0 for case in report["cases"])


def test_retrieval_evaluation_rejects_empty_cases() -> None:
    with pytest.raises(ValueError, match="at least one"):
        evaluate_retrieval(
            FaissRegulationRetriever(model=HashEmbeddingModel()),
            documents=(),
            cases=(),
        )


class _Case:
    def __init__(self, query: str, relevant_document_ids: tuple[str, ...]) -> None:
        self.query = query
        self.relevant_document_ids = relevant_document_ids


def _document(document_id: str, title: str) -> RegulatoryDocument:
    source = SourceRef(
        source_name="federal_register",
        source_url=f"https://www.federalregister.gov/d/{document_id}",
        retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
    )
    return RegulatoryDocument(
        document_id=document_id,
        title=title,
        published_on=date(2026, 8, 1),
        abstract=title,
        text_url=None,
        html_url=source.source_url,
        pdf_url=None,
        source=source,
    )
