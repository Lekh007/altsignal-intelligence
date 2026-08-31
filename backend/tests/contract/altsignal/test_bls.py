import json
from datetime import date

import httpx
import pytest

from vichara_portfolio.altsignal.adapters.bls import (
    BLSAdapter,
    BLSRequestBudget,
    BLSRequestBudgetExceeded,
)
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.shared.http import ResilientHttpClient


def test_bls_splits_keyless_history_into_ten_year_windows_and_normalizes_series() -> None:
    requested_windows: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requested_windows.append((body["startyear"], body["endyear"]))
        year = body["endyear"]
        return httpx.Response(
            200,
            headers={"content-type": "text/plain;charset=ISO-8859-1"},
            json={
                "status": "REQUEST_SUCCEEDED",
                "Results": {
                    "series": [
                        {
                            "seriesID": "CUSR0000SA0",
                            "data": [
                                {"year": year, "period": "M01", "value": "300.2"},
                                {"year": year, "period": "M02", "value": "-"},
                                {"year": year, "period": "M13", "value": "299.0"},
                            ],
                        },
                        {
                            "seriesID": "LNS14000000",
                            "data": [{"year": year, "period": "M01", "value": "4.1"}],
                        },
                        {
                            "seriesID": "CES0000000001",
                            "data": [{"year": year, "period": "M01", "value": "159000"}],
                        },
                    ]
                },
            },
        )

    client = httpx.Client(base_url="https://api.bls.gov", transport=httpx.MockTransport(handler))
    adapter = BLSAdapter(
        http=ResilientHttpClient(client, source_name="bls"),
        history_start=date(2014, 1, 1),
    )

    batch = adapter.fetch(
        sector=Sector(code="5415", name="Computer Systems Design and Related Services"),
        as_of_date=date(2025, 8, 30),
    )

    assert requested_windows == [("2014", "2023"), ("2024", "2025")]
    assert {item.series_key for item in batch.observations} == {
        "bls.cpi_all_urban",
        "bls.unemployment_rate",
        "bls.nonfarm_payroll",
    }
    assert all(item.observed_on.month == 1 for item in batch.observations)
    assert not any(item.observed_on.month == 13 for item in batch.observations)
    assert batch.caveat.startswith("BLS v1 is keyless")


def test_bls_request_budget_fails_closed_at_the_daily_limit(tmp_path) -> None:
    state_path = tmp_path / "bls-budget.json"
    budget = BLSRequestBudget(limit=2, state_path=state_path, today=lambda: date(2026, 8, 30))

    budget.reserve()
    budget.reserve()
    with pytest.raises(BLSRequestBudgetExceeded, match="exhausted"):
        budget.reserve()

    assert json.loads(state_path.read_text(encoding="utf-8")) == {
        "date": "2026-08-30",
        "count": 2,
    }


def test_bls_excludes_months_before_a_non_january_history_boundary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            json={
                "status": "REQUEST_SUCCEEDED",
                "Results": {
                    "series": [
                        {
                            "seriesID": "CUSR0000SA0",
                            "data": [
                                {"year": "2014", "period": "M05", "value": "299.0"},
                                {"year": "2014", "period": "M06", "value": "299.5"},
                            ],
                        }
                    ]
                },
            },
        )

    client = httpx.Client(base_url="https://api.bls.gov", transport=httpx.MockTransport(handler))
    adapter = BLSAdapter(
        http=ResilientHttpClient(client, source_name="bls"),
        history_start=date(2014, 6, 1),
    )

    batch = adapter.fetch(
        sector=Sector(code="5415", name="Computer Systems Design"),
        as_of_date=date(2014, 6, 30),
    )

    assert [item.observed_on for item in batch.observations] == [date(2014, 6, 1)]


def test_bls_request_budget_fails_closed_when_state_is_corrupt(tmp_path) -> None:
    state_path = tmp_path / "bls-budget.json"
    state_path.write_text("[]", encoding="utf-8")
    budget = BLSRequestBudget(limit=2, state_path=state_path, today=lambda: date(2026, 8, 30))

    with pytest.raises(BLSRequestBudgetExceeded, match="exhausted"):
        budget.reserve()


def test_bls_adapter_reserves_before_dispatching_a_second_window() -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            json={"status": "REQUEST_SUCCEEDED", "Results": {"series": []}},
        )

    client = httpx.Client(base_url="https://api.bls.gov", transport=httpx.MockTransport(handler))
    adapter = BLSAdapter(
        http=ResilientHttpClient(client, source_name="bls"),
        history_start=date(2014, 1, 1),
        request_budget=BLSRequestBudget(limit=1, today=lambda: date(2026, 8, 30)),
    )

    with pytest.raises(BLSRequestBudgetExceeded, match="exhausted"):
        adapter.fetch(
            sector=Sector(code="5415", name="Computer Systems Design"),
            as_of_date=date(2025, 8, 30),
        )

    assert requests == 1
