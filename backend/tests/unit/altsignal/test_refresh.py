from datetime import UTC, date, datetime

import pytest

from vichara_portfolio.altsignal.domain import (
    Observation,
    Sector,
    SourceBatch,
)
from vichara_portfolio.altsignal.service import AltSignalService
from vichara_portfolio.altsignal.testing import InMemorySnapshotRepository, StubSourceAdapter
from vichara_portfolio.shared.provenance import SourceRef


def _batch(source_name: str) -> SourceBatch:
    source = SourceRef(
        source_name=source_name,
        source_url=f"https://example.test/{source_name}",
        retrieved_at=datetime(2026, 8, 30, tzinfo=UTC),
        record_id=f"{source_name}-record",
    )
    return SourceBatch(
        source_name=source_name,
        observations=(
            Observation(
                series_key=f"{source_name}.value",
                observed_on=date(2026, 7, 31),
                published_on=date(2026, 8, 1),
                value=1.0,
                unit="index",
                source=source,
            ),
        ),
        documents=(),
        source=source,
        caveat=f"{source_name} fixture caveat",
    )


def test_refresh_reports_all_sources_and_is_idempotent() -> None:
    source_names = ("treasury", "bls", "world_bank", "federal_register", "usaspending")
    repository = InMemorySnapshotRepository()
    service = AltSignalService(
        adapters=tuple(StubSourceAdapter(_batch(name)) for name in source_names),
        repository=repository,
    )
    sector = Sector(code="5415", name="Computer Systems Design and Related Services")

    first = service.refresh(sector=sector, as_of_date=date(2026, 8, 30))
    second = service.refresh(sector=sector, as_of_date=date(2026, 8, 30))

    assert first.snapshot_id == second.snapshot_id
    assert repository.snapshot_count == 1
    assert [status.source_name for status in first.sources] == list(source_names)
    assert all(status.status == "succeeded" for status in first.sources)
    assert all(status.observation_count == 1 for status in first.sources)
    assert all(status.retrieved_at.tzinfo is not None for status in first.sources)


def test_refresh_preserves_successful_sources_when_one_source_fails() -> None:
    class FailingAdapter:
        source_name = "world_bank"

        def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
            raise TimeoutError("World Bank timed out")

    repository = InMemorySnapshotRepository()
    service = AltSignalService(
        adapters=(
            StubSourceAdapter(_batch("treasury")),
            StubSourceAdapter(_batch("bls")),
            FailingAdapter(),
            StubSourceAdapter(_batch("federal_register")),
            StubSourceAdapter(_batch("usaspending")),
        ),
        repository=repository,
    )

    result = service.refresh(
        sector=Sector(code="5415", name="Computer Systems Design and Related Services"),
        as_of_date=date(2026, 8, 30),
    )

    assert repository.snapshot_count == 1
    assert len(result.sources) == 5
    failed = next(status for status in result.sources if status.source_name == "world_bank")
    assert failed.status == "failed"
    assert failed.error == "World Bank timed out"
    assert sum(status.status == "succeeded" for status in result.sources) == 4


def test_refresh_namespace_prevents_fixture_and_live_snapshot_collisions() -> None:
    sector = Sector(code="5415", name="Computer Systems Design and Related Services")
    fixture = AltSignalService(
        adapters=(),
        repository=InMemorySnapshotRepository(),
        snapshot_namespace="fixture",
    )
    live = AltSignalService(
        adapters=(),
        repository=InMemorySnapshotRepository(),
        snapshot_namespace="live",
    )

    fixture_result = fixture.refresh(sector=sector, as_of_date=date(2026, 8, 30))
    live_result = live.refresh(sector=sector, as_of_date=date(2026, 8, 30))

    assert fixture_result.snapshot_id != live_result.snapshot_id


def test_refresh_does_not_mask_unexpected_adapter_bugs() -> None:
    class BuggyAdapter:
        source_name = "usaspending"

        def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
            del sector, as_of_date
            raise RuntimeError("unexpected adapter bug")

    service = AltSignalService(
        adapters=(BuggyAdapter(),),
        repository=InMemorySnapshotRepository(),
    )

    with pytest.raises(RuntimeError, match="unexpected adapter bug"):
        service.refresh(
            sector=Sector(code="5415", name="Computer Systems Design"),
            as_of_date=date(2026, 8, 30),
        )
