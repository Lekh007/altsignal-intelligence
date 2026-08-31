from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from vichara_portfolio.altsignal.adapters.repository import (
    AltSignalBatchRow,
    AltSignalBriefRow,
    AltSignalDocumentRow,
    AltSignalModelRunRow,
    AltSignalObservationRow,
    AltSignalSnapshotRow,
    AltSignalSourceStatusRow,
)
from vichara_portfolio.altsignal.application import AltSignalApplication
from vichara_portfolio.altsignal.briefing import ResearchBrief
from vichara_portfolio.altsignal.domain import (
    EvaluationResult,
    ForecastPoint,
    Sector,
    Snapshot,
    SourceBatch,
)
from vichara_portfolio.altsignal.testing import StubSourceAdapter
from vichara_portfolio.shared.db import Base
from vichara_portfolio.shared.provenance import SourceRef


class FixedEvaluator:
    def evaluate(self, snapshot: Snapshot) -> EvaluationResult:
        point = ForecastPoint(
            trained_through=date(2026, 8, 1),
            forecast_for=date(2026, 9, 1),
            actual=None,
            predicted=1.0,
            naive_predicted=1.0,
        )
        return EvaluationResult(
            run_id="run-application",
            snapshot_id=snapshot.snapshot_id,
            model_framework="pytorch",
            target_series="usaspending.541330.obligations",
            evaluation_points=1,
            model_mae=0.0,
            model_rmse=0.0,
            naive_mae=0.0,
            naive_rmse=0.0,
            latest_anomaly_score=0.0,
            predictions=(),
            next_forecast=point,
            artifact_path=Path("model.pt"),
        )


class FixedBriefService:
    def brief(
        self,
        *,
        snapshot: Snapshot,
        evaluation: EvaluationResult,
        question: str,
    ) -> ResearchBrief:
        return ResearchBrief(
            title="Brief",
            answer=f"{question} for {snapshot.sector.name}",
            claims=(),
            citations=(),
            verified=True,
            verification_errors=(),
            tool_trace=(),
            model_provider=evaluation.run_id,
        )


def test_application_composes_refresh_evaluate_and_brief_over_sql() -> None:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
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
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    source = SourceRef(
        source_name="empty-source",
        source_url="https://example.com/source",
        retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
    )
    adapter = StubSourceAdapter(
        SourceBatch(
            source_name="empty-source",
            observations=(),
            documents=(),
            source=source,
            caveat="No rows.",
        )
    )
    application = AltSignalApplication(
        session_factory=sessions,
        adapters=(adapter,),
        evaluator=FixedEvaluator(),
        brief_service=FixedBriefService(),
    )
    sector = Sector(code="541330", name="Engineering Services")

    refresh = application.refresh(sector=sector, as_of_date=date(2026, 8, 30))
    evaluation = application.evaluate(snapshot_id=refresh.snapshot_id)
    brief = application.brief(snapshot_id=refresh.snapshot_id, question="What changed?")

    assert evaluation.run_id == "run-application"
    assert brief.answer == "What changed? for Engineering Services"
    assert adapter.calls == 1
