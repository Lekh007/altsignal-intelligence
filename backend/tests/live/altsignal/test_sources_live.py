from datetime import date

import httpx
import pytest

from vichara_portfolio.altsignal.adapters.bls import BLSAdapter
from vichara_portfolio.altsignal.adapters.federal_register import FederalRegisterAdapter
from vichara_portfolio.altsignal.adapters.treasury import TreasuryAuctionAdapter
from vichara_portfolio.altsignal.adapters.usaspending import USAspendingAdapter
from vichara_portfolio.altsignal.adapters.world_bank import WorldBankAdapter
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.shared.http import ResilientHttpClient

pytestmark = pytest.mark.live


def test_all_five_keyless_public_sources_return_provenanced_data() -> None:
    client = httpx.Client(timeout=60.0, headers={"User-Agent": "AltSignal-live-test/0.1"})
    history_start = date(2022, 1, 1)

    def resilient(source_name: str) -> ResilientHttpClient:
        return ResilientHttpClient(client, source_name=source_name, backoff_seconds=0.1)

    adapters = (
        USAspendingAdapter(http=resilient("usaspending"), history_start=history_start),
        FederalRegisterAdapter(
            http=resilient("federal_register"),
            history_start=history_start,
            result_limit=5,
        ),
        BLSAdapter(http=resilient("bls"), history_start=history_start),
        TreasuryAuctionAdapter(http=resilient("treasury"), history_start=history_start),
        WorldBankAdapter(http=resilient("world_bank")),
    )
    sector = Sector(
        code="541330",
        name="Engineering Services",
        regulatory_terms=("artificial intelligence",),
    )

    batches = tuple(
        adapter.fetch(sector=sector, as_of_date=date(2026, 8, 30)) for adapter in adapters
    )

    assert {batch.source_name for batch in batches} == {
        "usaspending",
        "federal_register",
        "bls",
        "treasury",
        "world_bank",
    }
    assert all(batch.source.source_url.startswith("https://") for batch in batches)
    assert len(batches[0].observations) >= 12
    assert len(batches[1].documents) >= 1
    assert all(batch.observations or batch.documents for batch in batches)
