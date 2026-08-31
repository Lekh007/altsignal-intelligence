from datetime import UTC, date, datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vichara_portfolio.altsignal.api import router
from vichara_portfolio.altsignal.briefing import BriefClaimDraft, ResearchBrief
from vichara_portfolio.altsignal.domain import (
    EvaluationResult,
    ForecastPoint,
    Observation,
    RefreshResult,
    Sector,
    Snapshot,
    SourceBatch,
    SourceStatus,
)
from vichara_portfolio.shared.provenance import SourceRef


class FakeAltSignalApplication:
    def __init__(self) -> None:
        self.sector: Sector | None = None

    def refresh(self, *, sector: Sector, as_of_date: date) -> RefreshResult:
        self.sector = sector
        return RefreshResult(
            snapshot_id="snapshot-api",
            sector=sector,
            as_of_date=as_of_date,
            sources=(
                SourceStatus(
                    source_name="usaspending",
                    status="succeeded",
                    observation_count=24,
                    document_count=0,
                    retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
                    caveat="Revisions possible.",
                ),
            ),
        )

    def evaluate(self, *, snapshot_id: str) -> EvaluationResult:
        assert snapshot_id == "snapshot-api"
        forecast = ForecastPoint(
            trained_through=date(2026, 8, 1),
            forecast_for=date(2026, 9, 1),
            actual=None,
            predicted=165.0,
            naive_predicted=160.0,
        )
        return EvaluationResult(
            run_id="run-api",
            snapshot_id=snapshot_id,
            model_framework="pytorch",
            target_series="usaspending.541330.obligations",
            evaluation_points=6,
            model_mae=3.0,
            model_rmse=4.0,
            naive_mae=5.0,
            naive_rmse=6.0,
            latest_anomaly_score=1.2,
            predictions=(),
            next_forecast=forecast,
            artifact_path=Path("model.pt"),
        )

    def brief(self, *, snapshot_id: str, question: str) -> ResearchBrief:
        assert snapshot_id == "snapshot-api"
        assert question
        source = SourceRef(
            source_name="usaspending",
            source_url="https://api.usaspending.gov/evidence",
            retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
        )
        return ResearchBrief(
            title="Demand brief",
            answer="Demand increased. [signal-1]",
            claims=(BriefClaimDraft(text="Demand increased.", citation_ids=("signal-1",)),),
            citations=(source,),
            verified=True,
            verification_errors=(),
            tool_trace=(
                "latest_sector_signals",
                "model_evaluation",
                "search_regulations",
            ),
            model_provider="fixture/model",
        )

    def snapshot(self, snapshot_id: str) -> Snapshot:
        assert snapshot_id == "snapshot-api"
        source = SourceRef(
            source_name="usaspending",
            source_url="https://api.usaspending.gov/evidence",
            retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
            checksum="snapshot-checksum",
        )
        return Snapshot(
            snapshot_id=snapshot_id,
            sector=Sector(code="541330", name="Engineering Services"),
            as_of_date=date(2026, 8, 30),
            batches=(
                SourceBatch(
                    source_name="usaspending",
                    observations=(
                        Observation(
                            series_key="usaspending.federal_obligations",
                            observed_on=date(2026, 8, 1),
                            published_on=None,
                            value=100.0,
                            unit="USD obligated",
                            source=source,
                        ),
                    ),
                    documents=(),
                    source=source,
                    caveat="Revisions possible.",
                ),
            ),
            sources=(),
        )


def test_fastapi_exposes_refresh_evaluate_and_verified_brief() -> None:
    app = FastAPI()
    application = FakeAltSignalApplication()
    app.state.altsignal_application = application
    app.include_router(router)
    client = TestClient(app)

    refresh = client.post(
        "/api/altsignal/refresh",
        json={
            "sector_code": "541330",
            "sector_name": "Engineering Services",
            "regulatory_terms": ["AI procurement"],
            "as_of_date": "2026-08-30",
        },
    )
    evaluation = client.post(
        "/api/altsignal/evaluate",
        json={"snapshot_id": refresh.json()["snapshot_id"]},
    )
    brief = client.post(
        "/api/altsignal/brief",
        json={"snapshot_id": refresh.json()["snapshot_id"], "question": "What changed?"},
    )

    assert refresh.status_code == 200
    assert refresh.json()["sources"][0]["observation_count"] == 24
    assert application.sector == Sector(
        code="541330",
        name="Engineering Services",
        regulatory_terms=("AI procurement",),
    )
    assert evaluation.status_code == 200
    assert evaluation.json()["model_framework"] == "pytorch"
    assert evaluation.json()["next_forecast"]["predicted"] == 165.0
    assert brief.status_code == 200
    assert brief.json()["verified"] is True
    assert brief.json()["generation_latency_seconds"] == 0.0
    assert brief.json()["conclusion"] == ""
    assert brief.json()["conclusion_citation_ids"] == []
    assert brief.json()["tool_trace"] == [
        "latest_sector_signals",
        "model_evaluation",
        "search_regulations",
    ]
    snapshot = client.get("/api/altsignal/snapshots/snapshot-api")
    assert snapshot.status_code == 200
    assert snapshot.json()["sector_code"] == "541330"
    assert snapshot.json()["observations"][0]["checksum"] == "snapshot-checksum"
