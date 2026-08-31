"""Small, reproducible retrieval-quality reports for the AltSignal corpus.

The report is intentionally independent of an LLM: each query names the
document(s) that should be retrieved, and the metrics are computed directly
from FAISS ranks. This makes the artifact useful in a portfolio review and
safe to regenerate in fixture mode without network access.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vichara_portfolio.altsignal.briefing import RegulationRetriever
from vichara_portfolio.altsignal.domain import RegulatoryDocument


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    relevant_document_ids: tuple[str, ...]


def evaluate_retrieval(
    retriever: RegulationRetriever,
    *,
    documents: tuple[RegulatoryDocument, ...],
    cases: Sequence[RetrievalCase],
    top_k: int = 5,
) -> dict[str, object]:
    """Return Recall@k/MRR and per-query ranks for a deterministic corpus.

    ``relevant_document_ids`` may contain more than one document. Recall is
    the fraction of relevant IDs present in the top-k result, while reciprocal
    rank uses the first relevant hit. Empty case sets are rejected so an empty
    report cannot masquerade as a passing evaluation.
    """

    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not cases:
        raise ValueError("at least one retrieval evaluation case is required")

    details: list[dict[str, object]] = []
    recall_values: list[float] = []
    reciprocal_ranks: list[float] = []
    for case in cases:
        relevant = set(case.relevant_document_ids)
        if not relevant:
            raise ValueError(f"retrieval case {case.query!r} has no relevant document IDs")
        results = retriever.search(query=case.query, documents=documents, top_k=top_k)
        ranked_ids = [result.document.document_id for result in results]
        hits = [document_id for document_id in ranked_ids if document_id in relevant]
        recall = len(set(hits)) / len(relevant)
        first_rank = next(
            (
                rank
                for rank, document_id in enumerate(ranked_ids, start=1)
                if document_id in relevant
            ),
            None,
        )
        recall_values.append(recall)
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)
        details.append(
            {
                "query": case.query,
                "relevant_document_ids": sorted(relevant),
                "ranked_document_ids": ranked_ids,
                "hit_document_ids": hits,
                "recall_at_k": recall,
                "reciprocal_rank": 1.0 / first_rank if first_rank is not None else 0.0,
            }
        )

    return {
        "retriever_version": getattr(retriever, "version", retriever.__class__.__name__),
        "document_count": len(documents),
        "case_count": len(details),
        "top_k": top_k,
        "recall_at_k": sum(recall_values) / len(recall_values),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "cases": details,
    }
