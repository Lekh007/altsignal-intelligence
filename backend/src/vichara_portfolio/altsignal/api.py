from __future__ import annotations

from datetime import date, datetime
from typing import Protocol

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, model_validator

from vichara_portfolio.altsignal.briefing import ResearchBrief
from vichara_portfolio.altsignal.domain import EvaluationResult, RefreshResult, Sector, Snapshot

router = APIRouter(prefix="/api/altsignal", tags=["altsignal"])


class AltSignalApplicationPort(Protocol):
    def refresh(self, *, sector: Sector, as_of_date: date) -> RefreshResult: ...

    def evaluate(
        self,
        *,
        snapshot_id: str | None = None,
        sector: Sector | None = None,
        as_of_date: date | None = None,
    ) -> EvaluationResult: ...

    def brief(
        self,
        *,
        snapshot_id: str | None = None,
        sector: Sector | None = None,
        as_of_date: date | None = None,
        question: str,
    ) -> ResearchBrief: ...

    def snapshot(self, snapshot_id: str) -> Snapshot: ...


class RefreshRequest(BaseModel):
    sector_code: str = Field(min_length=2, max_length=64)
    sector_name: str = Field(min_length=2, max_length=255)
    regulatory_terms: tuple[str, ...] = ()
    as_of_date: date


class SourceStatusResponse(BaseModel):
    source_name: str
    status: str
    observation_count: int
    document_count: int
    retrieved_at: datetime
    caveat: str
    error: str | None


class RefreshResponse(BaseModel):
    snapshot_id: str
    sector_code: str
    sector_name: str
    as_of_date: date
    sources: tuple[SourceStatusResponse, ...]


class EvaluateRequest(BaseModel):
    snapshot_id: str | None = Field(default=None, min_length=1)
    sector_code: str | None = Field(default=None, min_length=2, max_length=64)
    sector_name: str | None = Field(default=None, min_length=2, max_length=255)
    as_of_date: date | None = None

    @model_validator(mode="after")
    def require_snapshot_or_sector(self) -> EvaluateRequest:
        if self.snapshot_id is None and (self.sector_code is None or self.as_of_date is None):
            raise ValueError("Provide snapshot_id or sector_code and as_of_date")
        if self.snapshot_id is None and self.sector_name is None:
            raise ValueError("sector_name is required when selecting a sector")
        return self


class ForecastPointResponse(BaseModel):
    trained_through: date
    forecast_for: date
    actual: float | None
    predicted: float
    naive_predicted: float
    seasonal_naive_predicted: float | None = None


class EvaluationResponse(BaseModel):
    run_id: str
    snapshot_id: str
    model_framework: str
    target_series: str
    evaluation_points: int
    model_mae: float
    model_rmse: float
    naive_mae: float
    naive_rmse: float
    seasonal_naive_mae: float
    seasonal_naive_rmse: float
    directional_accuracy: float
    train_points: int
    validation_points: int
    test_points: int
    feature_names: tuple[str, ...]
    model_version: str
    checkpoint_sha256: str | None
    checkpoint_reload_verified: bool
    latest_anomaly_score: float
    predictions: tuple[ForecastPointResponse, ...]
    next_forecast: ForecastPointResponse
    artifact_path: str


class BriefRequest(BaseModel):
    snapshot_id: str | None = Field(default=None, min_length=1)
    sector_code: str | None = Field(default=None, min_length=2, max_length=64)
    sector_name: str | None = Field(default=None, min_length=2, max_length=255)
    as_of_date: date | None = None
    question: str = Field(min_length=3, max_length=1000)

    @model_validator(mode="after")
    def require_snapshot_or_sector(self) -> BriefRequest:
        if self.snapshot_id is None and (self.sector_code is None or self.as_of_date is None):
            raise ValueError("Provide snapshot_id or sector_code and as_of_date")
        if self.snapshot_id is None and self.sector_name is None:
            raise ValueError("sector_name is required when selecting a sector")
        return self


class ClaimResponse(BaseModel):
    text: str
    citation_ids: tuple[str, ...]


class CitationResponse(BaseModel):
    source_name: str
    source_url: str
    retrieved_at: datetime
    record_id: str | None
    field_path: str | None
    checksum: str | None = None


class SourceFreshnessResponse(SourceStatusResponse):
    pass


class BriefResponse(BaseModel):
    title: str
    answer: str
    claims: tuple[ClaimResponse, ...]
    citations: tuple[CitationResponse, ...]
    verified: bool
    verification_errors: tuple[str, ...]
    tool_trace: tuple[str, ...]
    model_provider: str
    question: str
    sector_code: str
    sector_name: str
    as_of_date: date | None
    thesis: str
    evidence: tuple[ClaimResponse, ...]
    counter_evidence: tuple[ClaimResponse, ...]
    model_signal: str
    conclusion: str
    caveats: tuple[str, ...]
    thesis_citation_ids: tuple[str, ...]
    model_signal_citation_ids: tuple[str, ...]
    conclusion_citation_ids: tuple[str, ...]
    source_freshness: tuple[SourceFreshnessResponse, ...]
    generated_at: datetime
    generation_latency_seconds: float
    model_version: str
    retriever_version: str
    snapshot_id: str
    brief_id: str | None


class ObservationResponse(BaseModel):
    series_key: str
    observed_on: date
    published_on: date | None
    value: float
    unit: str
    source_name: str
    source_url: str
    retrieved_at: datetime
    checksum: str | None = None
    record_id: str | None
    field_path: str | None


class DocumentResponse(BaseModel):
    document_id: str
    title: str
    published_on: date
    abstract: str
    text_url: str | None
    html_url: str
    pdf_url: str | None
    source_name: str
    source_url: str
    retrieved_at: datetime
    checksum: str | None = None
    body_source_name: str | None = None
    body_source_url: str | None = None
    body_retrieved_at: datetime | None = None
    body_checksum: str | None = None
    body_record_id: str | None = None
    body_field_path: str | None = None


class SnapshotResponse(BaseModel):
    snapshot_id: str
    sector_code: str
    sector_name: str
    as_of_date: date
    sources: tuple[SourceStatusResponse, ...]
    observations: tuple[ObservationResponse, ...]
    documents: tuple[DocumentResponse, ...]


@router.post("/refresh", response_model=RefreshResponse)
def refresh(body: RefreshRequest, request: Request) -> RefreshResponse:
    application: AltSignalApplicationPort = request.app.state.altsignal_application
    result = application.refresh(
        sector=Sector(
            code=body.sector_code,
            name=body.sector_name,
            regulatory_terms=body.regulatory_terms,
        ),
        as_of_date=body.as_of_date,
    )
    return RefreshResponse(
        snapshot_id=result.snapshot_id,
        sector_code=result.sector.code,
        sector_name=result.sector.name,
        as_of_date=result.as_of_date,
        sources=tuple(
            SourceStatusResponse.model_validate(item, from_attributes=True)
            for item in result.sources
        ),
    )


@router.post("/evaluate", response_model=EvaluationResponse)
def evaluate(body: EvaluateRequest, request: Request) -> EvaluationResponse:
    application: AltSignalApplicationPort = request.app.state.altsignal_application
    try:
        if body.snapshot_id is not None:
            result = application.evaluate(snapshot_id=body.snapshot_id)
        else:
            result = application.evaluate(
                sector=Sector(
                    code=body.sector_code or "",
                    name=body.sector_name or "",
                ),
                as_of_date=body.as_of_date,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return EvaluationResponse(
        run_id=result.run_id,
        snapshot_id=result.snapshot_id,
        model_framework=result.model_framework,
        target_series=result.target_series,
        evaluation_points=result.evaluation_points,
        model_mae=result.model_mae,
        model_rmse=result.model_rmse,
        naive_mae=result.naive_mae,
        naive_rmse=result.naive_rmse,
        seasonal_naive_mae=result.seasonal_naive_mae,
        seasonal_naive_rmse=result.seasonal_naive_rmse,
        directional_accuracy=result.directional_accuracy,
        train_points=result.train_points,
        validation_points=result.validation_points,
        test_points=result.test_points,
        feature_names=result.feature_names,
        model_version=result.model_version,
        checkpoint_sha256=result.checkpoint_sha256,
        checkpoint_reload_verified=result.checkpoint_reload_verified,
        latest_anomaly_score=result.latest_anomaly_score,
        predictions=tuple(
            ForecastPointResponse.model_validate(point, from_attributes=True)
            for point in result.predictions
        ),
        next_forecast=ForecastPointResponse.model_validate(
            result.next_forecast, from_attributes=True
        ),
        artifact_path=str(result.artifact_path),
    )


@router.post("/brief", response_model=BriefResponse)
def brief(body: BriefRequest, request: Request) -> BriefResponse:
    application: AltSignalApplicationPort = request.app.state.altsignal_application
    try:
        if body.snapshot_id is not None:
            result = application.brief(snapshot_id=body.snapshot_id, question=body.question)
        else:
            result = application.brief(
                sector=Sector(
                    code=body.sector_code or "",
                    name=body.sector_name or "",
                ),
                as_of_date=body.as_of_date,
                question=body.question,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BriefResponse(
        title=result.title,
        answer=result.answer,
        claims=tuple(
            ClaimResponse.model_validate(item, from_attributes=True) for item in result.claims
        ),
        citations=tuple(
            CitationResponse(
                source_name=item.source_name,
                source_url=item.source_url,
                retrieved_at=item.retrieved_at,
                record_id=item.record_id,
                field_path=item.field_path,
                checksum=item.checksum,
            )
            for item in result.citations
        ),
        verified=result.verified,
        verification_errors=result.verification_errors,
        tool_trace=result.tool_trace,
        model_provider=result.model_provider,
        question=result.question,
        sector_code=result.sector_code,
        sector_name=result.sector_name,
        as_of_date=result.as_of_date,
        thesis=result.thesis,
        evidence=tuple(
            ClaimResponse.model_validate(item, from_attributes=True) for item in result.evidence
        ),
        counter_evidence=tuple(
            ClaimResponse.model_validate(item, from_attributes=True)
            for item in result.counter_evidence
        ),
        model_signal=result.model_signal,
        conclusion=result.conclusion,
        caveats=result.caveats,
        thesis_citation_ids=result.thesis_citation_ids,
        model_signal_citation_ids=result.model_signal_citation_ids,
        conclusion_citation_ids=result.conclusion_citation_ids,
        source_freshness=tuple(
            SourceFreshnessResponse.model_validate(item, from_attributes=True)
            for item in result.source_freshness
        ),
        generated_at=result.generated_at,
        generation_latency_seconds=result.generation_latency_seconds,
        model_version=result.model_version,
        retriever_version=result.retriever_version,
        snapshot_id=result.snapshot_id,
        brief_id=result.brief_id,
    )


@router.get("/snapshots/{snapshot_id}", response_model=SnapshotResponse)
def snapshot(snapshot_id: str, request: Request) -> SnapshotResponse:
    application: AltSignalApplicationPort = request.app.state.altsignal_application
    try:
        result = application.snapshot(snapshot_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    snapshot_value = result
    observations = tuple(
        item
        for batch in snapshot_value.batches
        for item in batch.observations
    )
    documents = tuple(item for batch in snapshot_value.batches for item in batch.documents)
    return SnapshotResponse(
        snapshot_id=snapshot_value.snapshot_id,
        sector_code=snapshot_value.sector.code,
        sector_name=snapshot_value.sector.name,
        as_of_date=snapshot_value.as_of_date,
        sources=tuple(
            SourceStatusResponse.model_validate(item, from_attributes=True)
            for item in snapshot_value.sources
        ),
        observations=tuple(
            ObservationResponse(
                series_key=item.series_key,
                observed_on=item.observed_on,
                published_on=item.published_on,
                value=item.value,
                unit=item.unit,
                source_name=item.source.source_name,
                source_url=item.source.source_url,
                retrieved_at=item.source.retrieved_at,
                checksum=item.source.checksum,
                record_id=item.source.record_id,
                field_path=item.source.field_path,
            )
            for item in observations
        ),
        documents=tuple(
            DocumentResponse(
                document_id=item.document_id,
                title=item.title,
                published_on=item.published_on,
                abstract=item.abstract,
                text_url=item.text_url,
                html_url=item.html_url,
                pdf_url=item.pdf_url,
                source_name=item.source.source_name,
                source_url=item.source.source_url,
                retrieved_at=item.source.retrieved_at,
                checksum=item.source.checksum,
                body_source_name=item.body_source.source_name if item.body_source else None,
                body_source_url=item.body_source.source_url if item.body_source else None,
                body_retrieved_at=item.body_source.retrieved_at if item.body_source else None,
                body_checksum=item.body_source.checksum if item.body_source else None,
                body_record_id=item.body_source.record_id if item.body_source else None,
                body_field_path=item.body_source.field_path if item.body_source else None,
            )
            for item in documents
        ),
    )
