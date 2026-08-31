from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, Session, mapped_column

from vichara_portfolio.altsignal.briefing import ResearchBrief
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


class AltSignalSnapshotRow(Base):
    __tablename__ = "altsignal_snapshots"

    snapshot_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sector_code: Mapped[str] = mapped_column(String(64), nullable=False)
    sector_name: Mapped[str] = mapped_column(String(255), nullable=False)
    regulatory_terms: Mapped[str] = mapped_column(Text, nullable=False, default="")
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)


class AltSignalSourceStatusRow(Base):
    __tablename__ = "altsignal_source_statuses"
    __table_args__ = (UniqueConstraint("snapshot_id", "source_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("altsignal_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    document_count: Mapped[int] = mapped_column(Integer, nullable=False)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    caveat: Mapped[str] = mapped_column(Text, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)


class AltSignalBatchRow(Base):
    __tablename__ = "altsignal_batches"
    __table_args__ = (UniqueConstraint("snapshot_id", "source_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("altsignal_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    caveat: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    checksum: Mapped[str | None] = mapped_column(String(128))
    record_id: Mapped[str | None] = mapped_column(String(255))
    field_path: Mapped[str | None] = mapped_column(Text)


class AltSignalObservationRow(Base):
    __tablename__ = "altsignal_observations"
    __table_args__ = (UniqueConstraint("snapshot_id", "series_key", "observed_on"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("altsignal_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    batch_source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    batch_caveat: Mapped[str] = mapped_column(Text, nullable=False)
    series_key: Mapped[str] = mapped_column(String(255), nullable=False)
    observed_on: Mapped[date] = mapped_column(Date, nullable=False)
    published_on: Mapped[date | None] = mapped_column(Date)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(100), nullable=False)
    source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    checksum: Mapped[str | None] = mapped_column(String(128))
    record_id: Mapped[str | None] = mapped_column(String(255))
    field_path: Mapped[str | None] = mapped_column(Text)


class AltSignalDocumentRow(Base):
    __tablename__ = "altsignal_documents"
    __table_args__ = (UniqueConstraint("snapshot_id", "document_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("altsignal_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    batch_source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    batch_caveat: Mapped[str] = mapped_column(Text, nullable=False)
    document_id: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    published_on: Mapped[date] = mapped_column(Date, nullable=False)
    abstract: Mapped[str] = mapped_column(Text, nullable=False)
    text_url: Mapped[str | None] = mapped_column(Text)
    body_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    body_source_name: Mapped[str | None] = mapped_column(String(100))
    body_source_url: Mapped[str | None] = mapped_column(Text)
    body_retrieved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    body_checksum: Mapped[str | None] = mapped_column(String(128))
    body_record_id: Mapped[str | None] = mapped_column(String(255))
    body_field_path: Mapped[str | None] = mapped_column(Text)
    html_url: Mapped[str] = mapped_column(Text, nullable=False)
    pdf_url: Mapped[str | None] = mapped_column(Text)
    source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    checksum: Mapped[str | None] = mapped_column(String(128))
    record_id: Mapped[str | None] = mapped_column(String(255))
    field_path: Mapped[str | None] = mapped_column(Text)


class AltSignalModelRunRow(Base):
    __tablename__ = "altsignal_model_runs"

    run_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("altsignal_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    model_framework: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(255), nullable=False)
    target_series: Mapped[str] = mapped_column(String(255), nullable=False)
    evaluation_points: Mapped[int] = mapped_column(Integer, nullable=False)
    train_points: Mapped[int] = mapped_column(Integer, nullable=False)
    validation_points: Mapped[int] = mapped_column(Integer, nullable=False)
    test_points: Mapped[int] = mapped_column(Integer, nullable=False)
    model_mae: Mapped[float] = mapped_column(Float, nullable=False)
    model_rmse: Mapped[float] = mapped_column(Float, nullable=False)
    naive_mae: Mapped[float] = mapped_column(Float, nullable=False)
    naive_rmse: Mapped[float] = mapped_column(Float, nullable=False)
    seasonal_naive_mae: Mapped[float] = mapped_column(Float, nullable=False)
    seasonal_naive_rmse: Mapped[float] = mapped_column(Float, nullable=False)
    directional_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    latest_anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    checkpoint_sha256: Mapped[str | None] = mapped_column(String(128))
    checkpoint_reload_verified: Mapped[bool] = mapped_column(Boolean, nullable=False)
    feature_names_json: Mapped[str] = mapped_column(Text, nullable=False)
    predictions_json: Mapped[str] = mapped_column(Text, nullable=False)
    next_forecast_json: Mapped[str] = mapped_column(Text, nullable=False)


class AltSignalBriefRow(Base):
    __tablename__ = "altsignal_briefs"

    brief_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("altsignal_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False)
    model_provider: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(255), nullable=False)
    retriever_version: Mapped[str] = mapped_column(String(255), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


class AltSignalRepository:
    """SQL adapter for the snapshot repository port.

    The snapshot identifier and database constraints make refresh replay safe. A
    second save returns the first durable snapshot without inserting child rows.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, snapshot: Snapshot) -> Snapshot:
        existing = self.get(snapshot.snapshot_id)
        if existing is not None:
            return existing

        self._session.add(
            AltSignalSnapshotRow(
                snapshot_id=snapshot.snapshot_id,
                sector_code=snapshot.sector.code,
                sector_name=snapshot.sector.name,
                regulatory_terms="\n".join(snapshot.sector.regulatory_terms),
                as_of_date=snapshot.as_of_date,
            )
        )
        # These ORM rows intentionally have no relationships; flush the parent
        # explicitly before inserting FK-constrained source children.
        self._session.flush()
        self._session.add_all(
            [
                AltSignalSourceStatusRow(
                    snapshot_id=snapshot.snapshot_id,
                    source_name=status.source_name,
                    status=status.status,
                    observation_count=status.observation_count,
                    document_count=status.document_count,
                    retrieved_at=status.retrieved_at,
                    caveat=status.caveat,
                    error=status.error,
                )
                for status in snapshot.sources
            ]
        )
        for batch in snapshot.batches:
            self._session.add(
                AltSignalBatchRow(
                    snapshot_id=snapshot.snapshot_id,
                    source_name=batch.source_name,
                    caveat=batch.caveat,
                    source_url=batch.source.source_url,
                    retrieved_at=batch.source.retrieved_at,
                    checksum=batch.source.checksum,
                    record_id=batch.source.record_id,
                    field_path=batch.source.field_path,
                )
            )
            self._session.add_all(
                [
                    self._observation_row(snapshot.snapshot_id, batch, item)
                    for item in batch.observations
                ]
            )
            self._session.add_all(
                [self._document_row(snapshot.snapshot_id, batch, item) for item in batch.documents]
            )
        self._session.flush()
        saved = self.get(snapshot.snapshot_id)
        if saved is None:  # pragma: no cover - guards a broken session/ORM mapping
            raise RuntimeError(f"Snapshot {snapshot.snapshot_id} was not persisted")
        return saved

    def get(self, snapshot_id: str) -> Snapshot | None:
        snapshot = self._session.get(AltSignalSnapshotRow, snapshot_id)
        if snapshot is None:
            return None
        statuses = (
            self._session.query(AltSignalSourceStatusRow)
            .filter_by(snapshot_id=snapshot_id)
            .order_by(AltSignalSourceStatusRow.id)
            .all()
        )
        batch_rows = (
            self._session.query(AltSignalBatchRow)
            .filter_by(snapshot_id=snapshot_id)
            .order_by(AltSignalBatchRow.id)
            .all()
        )
        observations = (
            self._session.query(AltSignalObservationRow)
            .filter_by(snapshot_id=snapshot_id)
            .order_by(AltSignalObservationRow.id)
            .all()
        )
        documents = (
            self._session.query(AltSignalDocumentRow)
            .filter_by(snapshot_id=snapshot_id)
            .order_by(AltSignalDocumentRow.id)
            .all()
        )
        batches = tuple(self._batch(row, observations, documents) for row in batch_rows)
        return Snapshot(
            snapshot_id=snapshot.snapshot_id,
            sector=Sector(
                code=snapshot.sector_code,
                name=snapshot.sector_name,
                regulatory_terms=tuple(filter(None, snapshot.regulatory_terms.split("\n"))),
            ),
            as_of_date=snapshot.as_of_date,
            batches=batches,
            sources=tuple(
                SourceStatus(
                    source_name=row.source_name,
                    status="succeeded" if row.status == "succeeded" else "failed",
                    observation_count=row.observation_count,
                    document_count=row.document_count,
                    retrieved_at=_aware(row.retrieved_at),
                    caveat=row.caveat,
                    error=row.error,
                )
                for row in statuses
            ),
        )

    def get_by_sector_date(self, *, sector_code: str, as_of_date: date) -> Snapshot | None:
        row = (
            self._session.query(AltSignalSnapshotRow)
            .filter_by(sector_code=sector_code, as_of_date=as_of_date)
            .order_by(AltSignalSnapshotRow.snapshot_id)
            .first()
        )
        return self.get(row.snapshot_id) if row is not None else None

    def save_evaluation(self, result: EvaluationResult) -> EvaluationResult:
        if self._session.get(AltSignalModelRunRow, result.run_id) is not None:
            return result
        self._session.add(
            AltSignalModelRunRow(
                run_id=result.run_id,
                snapshot_id=result.snapshot_id,
                created_at=datetime.now(UTC),
                model_framework=result.model_framework,
                model_version=result.model_version,
                target_series=result.target_series,
                evaluation_points=result.evaluation_points,
                train_points=result.train_points,
                validation_points=result.validation_points,
                test_points=result.test_points,
                model_mae=result.model_mae,
                model_rmse=result.model_rmse,
                naive_mae=result.naive_mae,
                naive_rmse=result.naive_rmse,
                seasonal_naive_mae=result.seasonal_naive_mae,
                seasonal_naive_rmse=result.seasonal_naive_rmse,
                directional_accuracy=result.directional_accuracy,
                latest_anomaly_score=result.latest_anomaly_score,
                artifact_path=str(result.artifact_path),
                checkpoint_sha256=result.checkpoint_sha256,
                checkpoint_reload_verified=result.checkpoint_reload_verified,
                feature_names_json=json.dumps(result.feature_names),
                predictions_json=json.dumps(
                    [_forecast_dict(point) for point in result.predictions]
                ),
                next_forecast_json=json.dumps(_forecast_dict(result.next_forecast)),
            )
        )
        self._session.flush()
        return result

    def get_latest_evaluation(self, snapshot_id: str) -> EvaluationResult | None:
        row = (
            self._session.query(AltSignalModelRunRow)
            .filter_by(snapshot_id=snapshot_id)
            .order_by(AltSignalModelRunRow.created_at.desc())
            .first()
        )
        if row is None:
            return None
        return _evaluation_from_row(row)

    def save_brief(self, brief: ResearchBrief, *, snapshot_id: str | None = None) -> ResearchBrief:
        if not brief.snapshot_id and snapshot_id:
            brief = ResearchBrief(**{**brief.__dict__, "snapshot_id": snapshot_id})
        brief_id = brief.brief_id or _brief_id(brief)
        if self._session.get(AltSignalBriefRow, brief_id) is None:
            self._session.add(
                AltSignalBriefRow(
                    brief_id=brief_id,
                    snapshot_id=brief.snapshot_id,
                    question=brief.question,
                    generated_at=brief.generated_at,
                    verified=brief.verified,
                    model_provider=brief.model_provider,
                    model_version=brief.model_version,
                    retriever_version=brief.retriever_version,
                    payload_json=json.dumps(_brief_payload(brief)),
                )
            )
            self._session.flush()
        return ResearchBrief(**{**brief.__dict__, "brief_id": brief_id})

    @staticmethod
    def _observation_row(
        snapshot_id: str, batch: SourceBatch, item: Observation
    ) -> AltSignalObservationRow:
        return AltSignalObservationRow(
            snapshot_id=snapshot_id,
            batch_source_name=batch.source_name,
            batch_caveat=batch.caveat,
            series_key=item.series_key,
            observed_on=item.observed_on,
            published_on=item.published_on,
            value=item.value,
            unit=item.unit,
            **_source_columns(item.source),
        )

    @staticmethod
    def _document_row(
        snapshot_id: str, batch: SourceBatch, item: RegulatoryDocument
    ) -> AltSignalDocumentRow:
        return AltSignalDocumentRow(
            snapshot_id=snapshot_id,
            batch_source_name=batch.source_name,
            batch_caveat=batch.caveat,
            document_id=item.document_id,
            title=item.title,
            published_on=item.published_on,
            abstract=item.abstract,
            text_url=item.text_url,
            body_text=item.text,
            **_body_source_columns(item.body_source),
            html_url=item.html_url,
            pdf_url=item.pdf_url,
            **_source_columns(item.source),
        )

    @staticmethod
    def _batch(
        batch: AltSignalBatchRow,
        observations: list[AltSignalObservationRow],
        documents: list[AltSignalDocumentRow],
    ) -> SourceBatch:
        source_observations = [
            row for row in observations if row.batch_source_name == batch.source_name
        ]
        source_documents = [row for row in documents if row.batch_source_name == batch.source_name]
        return SourceBatch(
            source_name=batch.source_name,
            observations=tuple(
                Observation(
                    series_key=row.series_key,
                    observed_on=row.observed_on,
                    published_on=row.published_on,
                    value=row.value,
                    unit=row.unit,
                    source=_source_ref(row),
                )
                for row in source_observations
            ),
            documents=tuple(
                RegulatoryDocument(
                    document_id=row.document_id,
                    title=row.title,
                    published_on=row.published_on,
                    abstract=row.abstract,
                    text_url=row.text_url,
                    html_url=row.html_url,
                    pdf_url=row.pdf_url,
                    source=_source_ref(row),
                    text=row.body_text,
                    body_source=_body_source_ref(row),
                )
                for row in source_documents
            ),
            source=SourceRef(
                source_name=batch.source_name,
                source_url=batch.source_url,
                retrieved_at=_aware(batch.retrieved_at),
                checksum=batch.checksum,
                record_id=batch.record_id,
                field_path=batch.field_path,
            ),
            caveat=batch.caveat,
        )


def _source_columns(source: SourceRef) -> dict[str, object]:
    return {
        "source_name": source.source_name,
        "source_url": source.source_url,
        "retrieved_at": source.retrieved_at,
        "checksum": source.checksum,
        "record_id": source.record_id,
        "field_path": source.field_path,
    }


def _body_source_columns(source: SourceRef | None) -> dict[str, object]:
    if source is None:
        return {
            "body_source_name": None,
            "body_source_url": None,
            "body_retrieved_at": None,
            "body_checksum": None,
            "body_record_id": None,
            "body_field_path": None,
        }
    return {
        "body_source_name": source.source_name,
        "body_source_url": source.source_url,
        "body_retrieved_at": source.retrieved_at,
        "body_checksum": source.checksum,
        "body_record_id": source.record_id,
        "body_field_path": source.field_path,
    }


def _source_ref(row: AltSignalObservationRow | AltSignalDocumentRow) -> SourceRef:
    return SourceRef(
        source_name=row.source_name,
        source_url=row.source_url,
        retrieved_at=_aware(row.retrieved_at),
        checksum=row.checksum,
        record_id=row.record_id,
        field_path=row.field_path,
    )


def _body_source_ref(row: AltSignalDocumentRow) -> SourceRef | None:
    if row.body_source_url is None or row.body_retrieved_at is None:
        return None
    return SourceRef(
        source_name=row.body_source_name or row.source_name,
        source_url=row.body_source_url,
        retrieved_at=_aware(row.body_retrieved_at),
        checksum=row.body_checksum,
        record_id=row.body_record_id,
        field_path=row.body_field_path,
    )


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _forecast_dict(point: ForecastPoint) -> dict[str, Any]:
    return {
        "trained_through": point.trained_through.isoformat(),
        "forecast_for": point.forecast_for.isoformat(),
        "actual": point.actual,
        "predicted": point.predicted,
        "naive_predicted": point.naive_predicted,
        "seasonal_naive_predicted": point.seasonal_naive_predicted,
    }


def _forecast_from_dict(payload: dict[str, Any]) -> ForecastPoint:
    return ForecastPoint(
        trained_through=date.fromisoformat(str(payload["trained_through"])),
        forecast_for=date.fromisoformat(str(payload["forecast_for"])),
        actual=float(payload["actual"]) if payload.get("actual") is not None else None,
        predicted=float(payload["predicted"]),
        naive_predicted=float(payload["naive_predicted"]),
        seasonal_naive_predicted=(
            float(payload["seasonal_naive_predicted"])
            if payload.get("seasonal_naive_predicted") is not None
            else None
        ),
    )


def _evaluation_from_row(row: AltSignalModelRunRow) -> EvaluationResult:
    predictions_payload = json.loads(row.predictions_json)
    next_payload = json.loads(row.next_forecast_json)
    return EvaluationResult(
        run_id=row.run_id,
        snapshot_id=row.snapshot_id,
        model_framework=row.model_framework,
        target_series=row.target_series,
        evaluation_points=row.evaluation_points,
        model_mae=row.model_mae,
        model_rmse=row.model_rmse,
        naive_mae=row.naive_mae,
        naive_rmse=row.naive_rmse,
        latest_anomaly_score=row.latest_anomaly_score,
        predictions=tuple(_forecast_from_dict(item) for item in predictions_payload),
        next_forecast=_forecast_from_dict(next_payload),
        artifact_path=Path(row.artifact_path),
        seasonal_naive_mae=row.seasonal_naive_mae,
        seasonal_naive_rmse=row.seasonal_naive_rmse,
        directional_accuracy=row.directional_accuracy,
        train_points=row.train_points,
        validation_points=row.validation_points,
        test_points=row.test_points,
        feature_names=tuple(json.loads(row.feature_names_json)),
        model_version=row.model_version,
        checkpoint_sha256=row.checkpoint_sha256,
        checkpoint_reload_verified=row.checkpoint_reload_verified,
    )


def _brief_id(brief: ResearchBrief) -> str:
    key = f"{brief.snapshot_id}:{brief.question}:{brief.generated_at.isoformat()}".encode()
    return hashlib.sha256(key).hexdigest()[:32]


def _brief_payload(brief: ResearchBrief) -> dict[str, Any]:
    return {
        "title": brief.title,
        "answer": brief.answer,
        "claims": [claim.model_dump(mode="json") for claim in brief.claims],
        "citations": [
            {
                "source_name": source.source_name,
                "source_url": source.source_url,
                "retrieved_at": source.retrieved_at.isoformat(),
                "checksum": source.checksum,
                "record_id": source.record_id,
                "field_path": source.field_path,
            }
            for source in brief.citations
        ],
        "verified": brief.verified,
        "verification_errors": list(brief.verification_errors),
        "tool_trace": list(brief.tool_trace),
        "model_provider": brief.model_provider,
        "question": brief.question,
        "sector_code": brief.sector_code,
        "sector_name": brief.sector_name,
        "as_of_date": brief.as_of_date.isoformat() if brief.as_of_date else None,
        "thesis": brief.thesis,
        "evidence": [claim.model_dump(mode="json") for claim in brief.evidence],
        "counter_evidence": [
            claim.model_dump(mode="json") for claim in brief.counter_evidence
        ],
        "model_signal": brief.model_signal,
        "conclusion": brief.conclusion,
        "caveats": list(brief.caveats),
        "thesis_citation_ids": list(brief.thesis_citation_ids),
        "model_signal_citation_ids": list(brief.model_signal_citation_ids),
        "conclusion_citation_ids": list(brief.conclusion_citation_ids),
        "source_freshness": [
            {
                "source_name": status.source_name,
                "status": status.status,
                "observation_count": status.observation_count,
                "document_count": status.document_count,
                "retrieved_at": status.retrieved_at.isoformat(),
                "caveat": status.caveat,
                "error": status.error,
            }
            for status in brief.source_freshness
        ],
        "generated_at": brief.generated_at.isoformat(),
        "generation_latency_seconds": brief.generation_latency_seconds,
        "model_version": brief.model_version,
        "retriever_version": brief.retriever_version,
        "snapshot_id": brief.snapshot_id,
    }
