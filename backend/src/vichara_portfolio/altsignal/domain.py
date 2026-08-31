from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from vichara_portfolio.shared.provenance import SourceRef


@dataclass(frozen=True)
class Sector:
    code: str
    name: str
    regulatory_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    series_key: str
    observed_on: date
    published_on: date | None
    value: float
    unit: str
    source: SourceRef


@dataclass(frozen=True)
class RegulatoryDocument:
    document_id: str
    title: str
    published_on: date
    abstract: str
    text_url: str | None
    html_url: str
    pdf_url: str | None
    source: SourceRef
    text: str = ""
    # Keep raw body-fetch provenance separate from the human-facing citation.
    body_source: SourceRef | None = None


@dataclass(frozen=True)
class SourceBatch:
    source_name: str
    observations: tuple[Observation, ...]
    documents: tuple[RegulatoryDocument, ...]
    source: SourceRef
    caveat: str


@dataclass(frozen=True)
class SourceStatus:
    source_name: str
    status: Literal["succeeded", "failed"]
    observation_count: int
    document_count: int
    retrieved_at: datetime
    caveat: str
    error: str | None = None


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    sector: Sector
    as_of_date: date
    batches: tuple[SourceBatch, ...]
    sources: tuple[SourceStatus, ...]


@dataclass(frozen=True)
class RefreshResult:
    snapshot_id: str
    sector: Sector
    as_of_date: date
    sources: tuple[SourceStatus, ...]


@dataclass(frozen=True)
class ForecastPoint:
    trained_through: date
    forecast_for: date
    actual: float | None
    predicted: float
    naive_predicted: float
    seasonal_naive_predicted: float | None = None


@dataclass(frozen=True)
class EvaluationResult:
    run_id: str
    snapshot_id: str
    model_framework: str
    target_series: str
    evaluation_points: int
    model_mae: float
    model_rmse: float
    naive_mae: float
    naive_rmse: float
    latest_anomaly_score: float
    predictions: tuple[ForecastPoint, ...]
    next_forecast: ForecastPoint
    artifact_path: Path
    seasonal_naive_mae: float = 0.0
    seasonal_naive_rmse: float = 0.0
    directional_accuracy: float = 0.0
    train_points: int = 0
    validation_points: int = 0
    test_points: int = 0
    feature_names: tuple[str, ...] = ()
    model_version: str = "altsignal-pytorch-mlp-v1"
    checkpoint_sha256: str | None = None
    checkpoint_reload_verified: bool = False
