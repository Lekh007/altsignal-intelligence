"""Run the complete AltSignal acceptance flow without network, API keys, or Ollama.

Usage:
    uv run python scripts/altsignal_demo.py
    uv run python scripts/altsignal_demo.py --as-of-date 2026-08-30
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from vichara_portfolio.altsignal.adapters.faiss import FaissRegulationRetriever
from vichara_portfolio.altsignal.adapters.fixture import (
    FixtureModelProvider,
    HashEmbeddingModel,
    fixture_adapters,
)
from vichara_portfolio.altsignal.adapters.mlflow import MlflowRunLogger
from vichara_portfolio.altsignal.adapters.repository import (
    AltSignalBriefRow,
    AltSignalModelRunRow,
    AltSignalSnapshotRow,
)
from vichara_portfolio.altsignal.application import AltSignalApplication
from vichara_portfolio.altsignal.briefing import CitedBriefService
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.altsignal.evaluation import TorchObligationsEvaluator
from vichara_portfolio.altsignal.retrieval_eval import RetrievalCase, evaluate_retrieval
from vichara_portfolio.shared.db import Base


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of-date", type=date.fromisoformat, default=date(2026, 8, 30))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".data/reports/altsignal-demo.json"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sector = Sector(
        code="5415",
        name="Computer Systems Design and Related Services",
        regulatory_terms=("AI procurement", "federal contracts"),
    )
    output_root = args.output.resolve().parent
    database_path = args.output.with_suffix(".db").resolve()
    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    _create_altsignal_tables(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    evaluator = TorchObligationsEvaluator(
        artifact_root=output_root / "models",
        run_logger=MlflowRunLogger(
            tracking_root=output_root / "mlflow",
            experiment_name="altsignal-fixture-demo",
        ),
        epochs=20,
        evaluation_points=6,
    )
    retriever = FaissRegulationRetriever(model=HashEmbeddingModel())
    application = AltSignalApplication(
        session_factory=sessions,
        adapters=fixture_adapters(),
        evaluator=evaluator,
        brief_service=CitedBriefService(model=FixtureModelProvider(), retriever=retriever),
        snapshot_namespace="fixture",
    )
    # Keep the CLI on the same three public application interfaces as the HTTP,
    # n8n, tests, and React surfaces.
    refresh = application.refresh(sector=sector, as_of_date=args.as_of_date)
    replay = application.refresh(sector=sector, as_of_date=args.as_of_date)
    evaluation = application.evaluate(snapshot_id=refresh.snapshot_id)
    brief = application.brief(
        snapshot_id=refresh.snapshot_id,
        question="What changed in federal demand and regulatory context?",
    )
    snapshot = application.snapshot(refresh.snapshot_id)
    with sessions() as session:
        snapshot_count = session.scalar(select(func.count()).select_from(AltSignalSnapshotRow))
    if refresh.snapshot_id != replay.snapshot_id or snapshot_count != 1:
        raise RuntimeError("fixture SQL refresh was not idempotent")
    if snapshot is None:  # pragma: no cover - protects a broken fixture repository
        raise RuntimeError("fixture snapshot was not persisted")

    if not brief.verified:
        raise RuntimeError(f"fixture brief failed verification: {brief.verification_errors}")
    retrieval_report = evaluate_retrieval(
        retriever,
        documents=tuple(document for batch in snapshot.batches for document in batch.documents),
        cases=(
            RetrievalCase("AI procurement reporting", ("fixture-1",)),
            RetrievalCase("federal contracting guidance", ("fixture-2",)),
        ),
        top_k=2,
    )
    retrieval_report_path = output_root / "retrieval-evaluation.json"
    retrieval_report_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "mode": "fixture",
                **retrieval_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with sessions() as session:
        model_run_count = session.scalar(select(func.count()).select_from(AltSignalModelRunRow))
        brief_count = session.scalar(select(func.count()).select_from(AltSignalBriefRow))
        saved_brief_id = session.execute(
            select(AltSignalBriefRow.brief_id)
            .where(AltSignalBriefRow.snapshot_id == snapshot.snapshot_id)
            .order_by(AltSignalBriefRow.generated_at.desc())
            .limit(1)
        ).scalar_one_or_none()

    payload: dict[str, Any] = {
        "refresh": asdict(refresh),
        "evaluation": asdict(evaluation),
        "brief": asdict(brief),
        "acceptance": {
            "all_five_sources_succeeded": all(
                status.status == "succeeded" for status in refresh.sources
            ),
            "idempotent_snapshot": snapshot_count == 1,
            "brief_verified": brief.verified,
            "faiss_retriever_version": retriever.version,
            "sql_persistence": {
                "database": str(database_path),
                "snapshot_count": snapshot_count,
                "model_run_count": model_run_count,
                "brief_count": brief_count,
                "brief_id": saved_brief_id,
            },
            "retrieval_evaluation": {
                **retrieval_report,
                "path": str(retrieval_report_path),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, default=_json_default, indent=2), encoding="utf-8")
    print(
        f"AltSignal fixture complete: snapshot={refresh.snapshot_id} "
        f"sources={len(refresh.sources)} verified={brief.verified} output={args.output}"
    )
    return 0


def _create_altsignal_tables(engine: Engine) -> None:
    Base.metadata.create_all(
        engine,
        tables=[
            Base.metadata.tables[name]
            for name in (
                "altsignal_snapshots",
                "altsignal_source_statuses",
                "altsignal_batches",
                "altsignal_observations",
                "altsignal_documents",
                "altsignal_model_runs",
                "altsignal_briefs",
            )
        ],
    )
    # The fixture command is intentionally runnable against an output directory
    # from an earlier checkout. ``create_all`` does not add columns to an
    # existing SQLite table, so apply the small additive compatibility upgrade
    # needed by the body-provenance fields introduced after the first demo.
    if engine.dialect.name != "sqlite":
        return
    document_columns = {
        column["name"] for column in inspect(engine).get_columns("altsignal_documents")
    }
    additions = {
        "body_text": "TEXT NOT NULL DEFAULT ''",
        "body_source_name": "VARCHAR(100)",
        "body_source_url": "TEXT",
        "body_retrieved_at": "DATETIME",
        "body_checksum": "VARCHAR(128)",
        "body_record_id": "VARCHAR(255)",
        "body_field_path": "TEXT",
    }
    missing = {
        name: definition for name, definition in additions.items() if name not in document_columns
    }
    if missing:
        with engine.begin() as connection:
            for name, definition in missing.items():
                connection.execute(
                    text(f"ALTER TABLE altsignal_documents ADD COLUMN {name} {definition}")
                )


def _json_default(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return json.dumps(value, default=_json_default)
    raise TypeError(f"Cannot encode {type(value).__name__}")


if __name__ == "__main__":
    raise SystemExit(main())
