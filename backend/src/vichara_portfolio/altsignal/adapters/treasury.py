from __future__ import annotations

from collections import defaultdict
from datetime import date
from statistics import fmean
from typing import Any
from urllib.parse import urlencode

from vichara_portfolio.altsignal.domain import Observation, Sector, SourceBatch
from vichara_portfolio.shared.http import ResilientHttpClient

AUCTIONS_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
    "v1/accounting/od/auctions_query"
)


class TreasuryAuctionAdapter:
    source_name = "treasury"

    def __init__(self, *, http: ResilientHttpClient, history_start: date) -> None:
        self._http = http
        self._history_start = history_start

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        del sector  # Treasury context is shared across sectors.
        query = urlencode(
            {
                "filter": (
                    "security_type:eq:Note,security_term:eq:10-Year,"
                    f"auction_date:gte:{self._history_start.isoformat()},"
                    f"auction_date:lte:{as_of_date.isoformat()}"
                ),
                "sort": "auction_date",
                "page[size]": 5000,
            }
        )
        result = self._http.get_json(f"{AUCTIONS_URL}?{query}", cache=True)
        payload: dict[str, Any] = result.payload
        by_month: dict[date, list[tuple[date, float]]] = defaultdict(list)
        for row in payload.get("data", []):
            auction_date = date.fromisoformat(str(row["auction_date"]))
            month = auction_date.replace(day=1)
            by_month[month].append((auction_date, float(row["high_yield"])))

        observations = tuple(
            Observation(
                series_key="treasury.10y_auction_high_yield",
                observed_on=month,
                published_on=max(item[0] for item in values),
                value=round(fmean(item[1] for item in values), 6),
                unit="percent",
                source=result.source,
            )
            for month, values in sorted(by_month.items())
        )
        return SourceBatch(
            source_name=self.source_name,
            observations=observations,
            documents=(),
            source=result.source,
            caveat=(
                "Auction high yield is market-rate context. It is not the average interest "
                "rate paid on outstanding Treasury debt and is not presented as a trading target."
            ),
        )
