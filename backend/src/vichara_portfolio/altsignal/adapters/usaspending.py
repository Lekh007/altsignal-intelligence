from __future__ import annotations

from datetime import date
from typing import Any

from vichara_portfolio.altsignal.domain import Observation, Sector, SourceBatch
from vichara_portfolio.shared.http import ResilientHttpClient

SPENDING_OVER_TIME_URL = "https://api.usaspending.gov/api/v2/search/spending_over_time/"
CONTRACT_AWARD_TYPES = ("A", "B", "C", "D")


class USAspendingAdapter:
    source_name = "usaspending"

    def __init__(self, *, http: ResilientHttpClient, history_start: date) -> None:
        self._http = http
        self._history_start = history_start

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        result = self._http.post_json(
            SPENDING_OVER_TIME_URL,
            idempotent=True,
            cache=True,
            json={
                "group": "month",
                "spending_level": "transactions",
                "filters": {
                    "time_period": [
                        {
                            "start_date": self._history_start.isoformat(),
                            "end_date": as_of_date.isoformat(),
                        }
                    ],
                    "award_type_codes": list(CONTRACT_AWARD_TYPES),
                    # The production endpoint accepts the legacy list form. The object form
                    # documented for some endpoints currently returns HTTP 400 here.
                    "naics_codes": [sector.code],
                },
            },
        )
        payload: dict[str, Any] = result.payload
        observations = tuple(
            Observation(
                series_key=f"usaspending.{sector.code}.obligations",
                observed_on=_fiscal_month_start(
                    int(row["time_period"]["fiscal_year"]),
                    int(row["time_period"]["month"]),
                ),
                published_on=None,
                value=float(row["aggregated_amount"]),
                unit="USD obligated",
                source=result.source,
            )
            for row in payload.get("results", [])
        )
        return SourceBatch(
            source_name=self.source_name,
            observations=observations,
            documents=(),
            source=result.source,
            caveat=(
                "USAspending refreshes daily, but source-system lags vary; DOD contract "
                "transactions may be delayed by 90 days. The API does not expose a reliable "
                "per-observation publication date, so retrieval time and this delay caveat "
                "remain visible to the analyst."
            ),
        )


def _fiscal_month_start(fiscal_year: int, fiscal_month: int) -> date:
    if not 1 <= fiscal_month <= 12:
        raise ValueError(f"fiscal month must be 1..12, got {fiscal_month}")
    if fiscal_month <= 3:
        calendar_year = fiscal_year - 1
        calendar_month = fiscal_month + 9
    else:
        calendar_year = fiscal_year
        calendar_month = fiscal_month - 3
    return date(calendar_year, calendar_month, 1)
