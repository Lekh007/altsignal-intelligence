from __future__ import annotations

from datetime import date
from typing import Any

from vichara_portfolio.altsignal.domain import Observation, Sector, SourceBatch
from vichara_portfolio.shared.http import ResilientHttpClient
from vichara_portfolio.shared.provenance import SourceRef

BASE_URL = "https://api.worldbank.org/v2/country/IND;USA/indicator"
INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",
    "FP.CPI.TOTL.ZG": "inflation",
}


class WorldBankAdapter:
    source_name = "world_bank"

    def __init__(self, *, http: ResilientHttpClient) -> None:
        self._http = http

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        del sector  # Country context is shared across sectors.
        observations: list[Observation] = []
        latest_source: SourceRef | None = None
        for indicator, label in INDICATORS.items():
            result = self._http.get_json(
                f"{BASE_URL}/{indicator}?format=json&per_page=100&mrv=10",
                cache=True,
            )
            latest_source = result.source
            payload: list[Any] = result.payload
            rows = payload[1] if len(payload) > 1 and payload[1] else []
            for row in rows:
                if row.get("value") is None:
                    continue
                observed_on = date(int(row["date"]), 12, 31)
                if observed_on > as_of_date:
                    continue
                country = str(row["countryiso3code"])
                observations.append(
                    Observation(
                        series_key=f"world_bank.{country}.{label}",
                        observed_on=observed_on,
                        published_on=None,
                        value=float(row["value"]),
                        unit="percent annual",
                        source=result.source,
                    )
                )
        if latest_source is None:
            raise ValueError("World Bank indicator configuration is empty")
        observations.sort(key=lambda item: (item.observed_on, item.series_key))
        return SourceBatch(
            source_name=self.source_name,
            observations=tuple(observations),
            documents=(),
            source=latest_source,
            caveat=(
                "World Bank indicators are slow-moving and mostly annual. They are displayed "
                "as comparative context and excluded from the monthly forecast feature set."
            ),
        )
