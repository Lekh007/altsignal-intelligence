from datetime import date

import httpx

from vichara_portfolio.altsignal.adapters.world_bank import WorldBankAdapter
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.shared.http import ResilientHttpClient


def test_world_bank_fetches_keyless_india_us_context_as_annual_observations() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        indicator = request.url.path.rsplit("/", 1)[-1]
        assert "/country/IND;USA/indicator/" in request.url.path
        assert request.url.params["format"] == "json"
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json=[
                {"page": 1, "pages": 1, "total": 2},
                [
                    {
                        "indicator": {"id": indicator},
                        "countryiso3code": "IND",
                        "date": "2025",
                        "value": 6.5,
                    },
                    {
                        "indicator": {"id": indicator},
                        "countryiso3code": "USA",
                        "date": "2025",
                        "value": 2.2,
                    },
                ],
            ],
        )

    client = httpx.Client(
        base_url="https://api.worldbank.org",
        transport=httpx.MockTransport(handler),
    )
    adapter = WorldBankAdapter(http=ResilientHttpClient(client, source_name="world_bank"))

    batch = adapter.fetch(
        sector=Sector(code="5415", name="Computer Systems Design and Related Services"),
        as_of_date=date(2026, 8, 30),
    )

    assert len(batch.observations) == 4
    assert {item.series_key for item in batch.observations} == {
        "world_bank.IND.gdp_growth",
        "world_bank.USA.gdp_growth",
        "world_bank.IND.inflation",
        "world_bank.USA.inflation",
    }
    assert all(item.observed_on == date(2025, 12, 31) for item in batch.observations)
    assert batch.caveat.startswith("World Bank indicators are slow-moving")
