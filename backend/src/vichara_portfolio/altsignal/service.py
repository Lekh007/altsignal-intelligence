from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime

import httpx

from vichara_portfolio.altsignal.domain import (
    RefreshResult,
    Sector,
    Snapshot,
    SourceStatus,
)
from vichara_portfolio.altsignal.ports import SnapshotRepository, SourceAdapter
from vichara_portfolio.shared.http import ContentTypeError, RetriesExhaustedError


class AltSignalService:
    def __init__(
        self,
        *,
        adapters: tuple[SourceAdapter, ...],
        repository: SnapshotRepository,
        snapshot_namespace: str = "default",
    ) -> None:
        self._adapters = adapters
        self._repository = repository
        self._snapshot_namespace = snapshot_namespace

    def refresh(self, *, sector: Sector, as_of_date: date) -> RefreshResult:
        snapshot_id = _snapshot_id(sector, as_of_date, self._snapshot_namespace)
        existing = self._repository.get(snapshot_id)
        if existing is not None:
            return _to_result(existing)

        batches = []
        statuses = []
        for adapter in self._adapters:
            try:
                batch = adapter.fetch(sector=sector, as_of_date=as_of_date)
            except (
                httpx.HTTPError,
                ContentTypeError,
                RetriesExhaustedError,
                OSError,
                ValueError,
                TypeError,
                KeyError,
            ) as exc:
                statuses.append(
                    SourceStatus(
                        source_name=adapter.source_name,
                        status="failed",
                        observation_count=0,
                        document_count=0,
                        retrieved_at=datetime.now(UTC),
                        caveat="Source unavailable for this snapshot.",
                        error=str(exc),
                    )
                )
                continue
            batches.append(batch)
            statuses.append(
                SourceStatus(
                    source_name=batch.source_name,
                    status="succeeded",
                    observation_count=len(batch.observations),
                    document_count=len(batch.documents),
                    retrieved_at=batch.source.retrieved_at,
                    caveat=batch.caveat,
                )
            )
        saved = self._repository.save(
            Snapshot(
                snapshot_id=snapshot_id,
                sector=sector,
                as_of_date=as_of_date,
                batches=tuple(batches),
                sources=tuple(statuses),
            )
        )
        return _to_result(saved)


def _snapshot_id(sector: Sector, as_of_date: date, namespace: str = "default") -> str:
    # Fixture and live runs are intentionally distinct: a local demo must never
    # satisfy a live refresh lookup for the same sector/date with synthetic data.
    key = f"{namespace}:{sector.code}:{as_of_date.isoformat()}".encode()
    return hashlib.sha256(key).hexdigest()[:20]


def _to_result(snapshot: Snapshot) -> RefreshResult:
    return RefreshResult(
        snapshot_id=snapshot.snapshot_id,
        sector=snapshot.sector,
        as_of_date=snapshot.as_of_date,
        sources=snapshot.sources,
    )
