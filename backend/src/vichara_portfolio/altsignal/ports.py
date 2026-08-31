from __future__ import annotations

from datetime import date
from typing import Protocol

from vichara_portfolio.altsignal.domain import Sector, Snapshot, SourceBatch


class SourceAdapter(Protocol):
    @property
    def source_name(self) -> str: ...

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch: ...


class SnapshotRepository(Protocol):
    def save(self, snapshot: Snapshot) -> Snapshot: ...

    def get(self, snapshot_id: str) -> Snapshot | None: ...
