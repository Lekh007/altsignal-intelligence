from datetime import date

import httpx

from vichara_portfolio.altsignal.adapters.usaspending import USAspendingAdapter
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.shared.http import ResilientHttpClient


def test_usaspending_fetches_monthly_sector_obligations_and_maps_fiscal_months() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v2/search/spending_over_time/"
        body = __import__("json").loads(request.content)
        assert body["group"] == "month"
        assert body["filters"]["naics_codes"] == ["5415"]
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "results": [
                    {
                        "time_period": {"fiscal_year": "2025", "month": "1"},
                        "aggregated_amount": 1250000.0,
                    },
                    {
                        "time_period": {"fiscal_year": "2025", "month": "4"},
                        "aggregated_amount": 1500000.0,
                    },
                ]
            },
        )

    client = httpx.Client(
        base_url="https://api.usaspending.gov",
        transport=httpx.MockTransport(handler),
    )
    adapter = USAspendingAdapter(
        http=ResilientHttpClient(client, source_name="usaspending"),
        history_start=date(2024, 10, 1),
    )

    batch = adapter.fetch(
        sector=Sector(code="5415", name="Computer Systems Design and Related Services"),
        as_of_date=date(2025, 9, 30),
    )

    assert [observation.observed_on for observation in batch.observations] == [
        date(2024, 10, 1),
        date(2025, 1, 1),
    ]
    assert [observation.value for observation in batch.observations] == [1250000.0, 1500000.0]
    assert all(observation.unit == "USD obligated" for observation in batch.observations)
    assert batch.caveat.startswith("USAspending refreshes daily")
