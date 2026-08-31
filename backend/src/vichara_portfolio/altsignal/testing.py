from __future__ import annotations

from datetime import date

from vichara_portfolio.altsignal.domain import Sector, Snapshot, SourceBatch


class StubSourceAdapter:
    def __init__(self, batch: SourceBatch) -> None:
        self._batch = batch
        self.calls = 0

    @property
    def source_name(self) -> str:
        return self._batch.source_name

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        self.calls += 1
        return self._batch


class InMemorySnapshotRepository:
    def __init__(self) -> None:
        self._snapshots: dict[str, Snapshot] = {}

    @property
    def snapshot_count(self) -> int:
        return len(self._snapshots)

    def save(self, snapshot: Snapshot) -> Snapshot:
        return self._snapshots.setdefault(snapshot.snapshot_id, snapshot)

    def get(self, snapshot_id: str) -> Snapshot | None:
        return self._snapshots.get(snapshot_id)
