"""Generate a network-free retrieval evaluation artifact for AltSignal.

Usage:
    uv run python scripts/altsignal_retrieval_eval.py
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime
from pathlib import Path

from vichara_portfolio.altsignal.adapters.faiss import FaissRegulationRetriever
from vichara_portfolio.altsignal.adapters.fixture import HashEmbeddingModel, fixture_adapters
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.altsignal.retrieval_eval import RetrievalCase, evaluate_retrieval


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".data/reports/altsignal-retrieval-evaluation.json"),
    )
    args = parser.parse_args()
    sector = Sector(code="5415", name="Computer Systems Design and Related Services")
    federal_register = next(
        adapter for adapter in fixture_adapters() if adapter.source_name == "federal_register"
    )
    documents = federal_register.fetch(sector=sector, as_of_date=date(2026, 8, 30)).documents
    retriever = FaissRegulationRetriever(model=HashEmbeddingModel())
    cases: tuple[RetrievalCase, ...] = (
        RetrievalCase("AI procurement reporting", ("fixture-1",)),
        RetrievalCase("federal contracting guidance", ("fixture-2",)),
    )
    report = evaluate_retrieval(retriever, documents=documents, cases=cases, top_k=2)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "fixture",
        **report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"AltSignal retrieval evaluation complete: recall@{report['top_k']}="
        f"{report['recall_at_k']:.3f} mrr={report['mrr']:.3f} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
