import json
from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session

from vichara_portfolio.altsignal.adapters.repository import (
    AltSignalBatchRow,
    AltSignalBriefRow,
    AltSignalDocumentRow,
    AltSignalModelRunRow,
    AltSignalObservationRow,
    AltSignalRepository,
    AltSignalSnapshotRow,
    AltSignalSourceStatusRow,
)
from vichara_portfolio.altsignal.briefing import BriefClaimDraft, ResearchBrief
from vichara_portfolio.altsignal.domain import (
    EvaluationResult,
    ForecastPoint,
    Observation,
    RegulatoryDocument,
    Sector,
    Snapshot,
    SourceBatch,
    SourceStatus,
)
from vichara_portfolio.shared.db import Base
from vichara_portfolio.shared.provenance import SourceRef


def test_sql_repository_round_trips_a_snapshot_without_duplicate_rows() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    _create_altsignal_tables(engine)
    retrieved_at = datetime(2026, 8, 30, 10, 0, tzinfo=UTC)
    source = SourceRef(
        source_name="usaspending",
        source_url="https://api.usaspending.gov/api/v2/search/spending_over_time/",
        retrieved_at=retrieved_at,
        record_id="541330",
        field_path="results[*].aggregated_amount",
    )
    body_source = SourceRef(
        source_name="usaspending",
        source_url="https://api.usaspending.gov/body/row-1.json",
        retrieved_at=retrieved_at,
        checksum="body-checksum",
        record_id="row-1",
        field_path="body",
    )
    snapshot = Snapshot(
        snapshot_id="snapshot-1",
        sector=Sector(code="541330", name="Engineering Services", regulatory_terms=("AI",)),
        as_of_date=date(2026, 8, 30),
        batches=(
            SourceBatch(
                source_name="usaspending",
                observations=(
                    Observation(
                        series_key="usaspending.federal_obligations",
                        observed_on=date(2026, 7, 1),
                        published_on=None,
                        value=42.5,
                        unit="USD",
                        source=source,
                    ),
                ),
                documents=(
                    RegulatoryDocument(
                        document_id="row-1",
                        title="Illustrative source document",
                        published_on=date(2026, 7, 1),
                        abstract="An illustrative body-backed record.",
                        text_url=body_source.source_url,
                        html_url="https://api.usaspending.gov/records/row-1",
                        pdf_url=None,
                        source=source,
                        text="Persisted body text.",
                        body_source=body_source,
                    ),
                ),
                source=source,
                caveat="Transactions can be revised.",
            ),
        ),
        sources=(
            SourceStatus(
                source_name="usaspending",
                status="succeeded",
                observation_count=1,
                document_count=1,
                retrieved_at=retrieved_at,
                caveat="Transactions can be revised.",
            ),
        ),
    )

    with Session(engine) as session:
        repository = AltSignalRepository(session)
        first = repository.save(snapshot)
        second = repository.save(snapshot)
        session.commit()

        assert first == second == snapshot
        assert repository.get("snapshot-1") == snapshot
        assert repository.get_by_sector_date(
            sector_code="541330", as_of_date=date(2026, 8, 30)
        ) == snapshot
        loaded = repository.get("snapshot-1")
        assert loaded is not None
        assert loaded.batches[0].documents[0].body_source == body_source
        assert session.scalar(select(func.count()).select_from(AltSignalSnapshotRow)) == 1


def test_sql_repository_preserves_an_empty_successful_source_batch() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    _create_altsignal_tables(engine)
    retrieved_at = datetime(2026, 8, 30, 10, 0, tzinfo=UTC)
    source = SourceRef(
        source_name="federal_register",
        source_url="https://www.federalregister.gov/api/v1/documents.json",
        retrieved_at=retrieved_at,
    )
    snapshot = Snapshot(
        snapshot_id="empty-batch",
        sector=Sector(code="541330", name="Engineering Services"),
        as_of_date=date(2026, 8, 30),
        batches=(
            SourceBatch(
                source_name="federal_register",
                observations=(),
                documents=(),
                source=source,
                caveat="No matching documents in the selected window.",
            ),
        ),
        sources=(
            SourceStatus(
                source_name="federal_register",
                status="succeeded",
                observation_count=0,
                document_count=0,
                retrieved_at=retrieved_at,
                caveat="No matching documents in the selected window.",
            ),
        ),
    )

    with Session(engine) as session:
        repository = AltSignalRepository(session)
        repository.save(snapshot)

        assert repository.get("empty-batch") == snapshot


def test_sql_repository_persists_evaluation_and_brief_lineage() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    _create_altsignal_tables(engine)
    retrieved_at = datetime(2026, 8, 30, 10, 0, tzinfo=UTC)
    source = SourceRef(
        source_name="usaspending",
        source_url="https://api.usaspending.gov/evidence",
        retrieved_at=retrieved_at,
    )
    snapshot = Snapshot(
        snapshot_id="lineage-snapshot",
        sector=Sector(code="5415", name="Computer Systems Design"),
        as_of_date=date(2026, 8, 30),
        batches=(SourceBatch("usaspending", (), (), source, "Revisions possible."),),
        sources=(SourceStatus("usaspending", "succeeded", 0, 0, retrieved_at, "Revisions."),),
    )
    point = ForecastPoint(
        trained_through=date(2026, 8, 1),
        forecast_for=date(2026, 9, 1),
        actual=None,
        predicted=120.0,
        naive_predicted=110.0,
        seasonal_naive_predicted=105.0,
    )
    evaluation = EvaluationResult(
        run_id="run-lineage",
        snapshot_id=snapshot.snapshot_id,
        model_framework="pytorch",
        target_series="usaspending.federal_obligations",
        evaluation_points=4,
        model_mae=1.0,
        model_rmse=2.0,
        naive_mae=3.0,
        naive_rmse=4.0,
        latest_anomaly_score=0.5,
        predictions=(point,),
        next_forecast=point,
        artifact_path=Path("model.pt"),
        seasonal_naive_mae=2.5,
        seasonal_naive_rmse=3.5,
        directional_accuracy=0.75,
        train_points=10,
        validation_points=3,
        test_points=4,
        feature_names=("lag_1",),
        model_version="test-v1",
        checkpoint_sha256="abc",
        checkpoint_reload_verified=True,
    )
    brief = ResearchBrief(
        title="Lineage brief",
        answer="A cited answer.",
        claims=(BriefClaimDraft(text="A cited fact.", citation_ids=("signal-1",)),),
        citations=(source,),
        verified=True,
        verification_errors=(),
        tool_trace=("latest_sector_signals",),
        model_provider="fixture/model",
        question="What changed?",
        sector_code="5415",
        sector_name="Computer Systems Design",
        as_of_date=date(2026, 8, 30),
        thesis="A thesis.",
        evidence=(BriefClaimDraft(text="A cited fact.", citation_ids=("signal-1",)),),
        counter_evidence=(),
        model_signal="No advice.",
        conclusion="A cited conclusion.",
        caveats=("Revisions possible.",),
        conclusion_citation_ids=("signal-1",),
        source_freshness=snapshot.sources,
        generated_at=datetime(2026, 8, 30, 11, 0, tzinfo=UTC),
        model_version="fixture/model",
        retriever_version="fixture-retriever",
        snapshot_id=snapshot.snapshot_id,
    )

    with Session(engine) as session:
        repository = AltSignalRepository(session)
        repository.save(snapshot)
        repository.save_evaluation(evaluation)
        saved_brief = repository.save_brief(brief)
        session.commit()
        assert repository.get_latest_evaluation(snapshot.snapshot_id) == evaluation
        assert saved_brief.brief_id is not None
        payload = json.loads(session.get(AltSignalBriefRow, saved_brief.brief_id).payload_json)
        assert payload["conclusion"] == "A cited conclusion."
        assert payload["conclusion_citation_ids"] == ["signal-1"]
        assert session.scalar(select(func.count()).select_from(AltSignalModelRunRow)) == 1
        assert session.scalar(select(func.count()).select_from(AltSignalBriefRow)) == 1


def _create_altsignal_tables(engine) -> None:
    """Keep the SQLite contract test independent of PostgreSQL-specific behavior."""
    Base.metadata.create_all(
        engine,
        tables=[
            AltSignalSnapshotRow.__table__,
            AltSignalSourceStatusRow.__table__,
            AltSignalBatchRow.__table__,
            AltSignalObservationRow.__table__,
            AltSignalDocumentRow.__table__,
            AltSignalModelRunRow.__table__,
            AltSignalBriefRow.__table__,
        ],
    )
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
