from datetime import date

import httpx

from vichara_portfolio.altsignal.adapters.treasury import TreasuryAuctionAdapter
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.shared.http import ResilientHttpClient


def test_treasury_uses_auction_high_yields_and_aggregates_them_monthly() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/auctions_query")
        assert "security_type:eq:Note" in request.url.params["filter"]
        assert "security_term:eq:10-Year" in request.url.params["filter"]
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "data": [
                    {"auction_date": "2026-07-08", "high_yield": "4.0000"},
                    {"auction_date": "2026-07-22", "high_yield": "4.2000"},
                    {"auction_date": "2026-08-19", "high_yield": "4.5000"},
                ]
            },
        )

    client = httpx.Client(
        base_url="https://api.fiscaldata.treasury.gov",
        transport=httpx.MockTransport(handler),
    )
    adapter = TreasuryAuctionAdapter(
        http=ResilientHttpClient(client, source_name="treasury"),
        history_start=date(2026, 7, 1),
    )

    batch = adapter.fetch(
        sector=Sector(code="5415", name="Computer Systems Design and Related Services"),
        as_of_date=date(2026, 8, 30),
    )

    assert [item.observed_on for item in batch.observations] == [
        date(2026, 7, 1),
        date(2026, 8, 1),
    ]
    assert [item.value for item in batch.observations] == [4.1, 4.5]
    assert all(item.series_key == "treasury.10y_auction_high_yield" for item in batch.observations)
    assert batch.caveat.startswith("Auction high yield")
