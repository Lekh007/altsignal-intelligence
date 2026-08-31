from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from vichara_portfolio.altsignal.domain import Observation, Sector, SourceBatch
from vichara_portfolio.shared.http import ResilientHttpClient
from vichara_portfolio.shared.provenance import SourceRef

BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
BLS_DAILY_REQUEST_LIMIT = 25
SERIES = {
    "CUSR0000SA0": ("bls.cpi_all_urban", "index 1982-84=100"),
    "LNS14000000": ("bls.unemployment_rate", "percent"),
    "CES0000000001": ("bls.nonfarm_payroll", "thousands of persons"),
}


class BLSRequestBudgetExceeded(ValueError):
    """Raised before a live BLS request would exceed the daily request cap."""


class BLSRequestBudget:
    """A small local request budget for BLS v1's keyless daily limit.

    ``state_path`` makes the cap survive process restarts in the production
    composition. Tests and callers that do not provide a path get an isolated
    in-memory budget. The date provider is injectable so rollover and boundary
    behavior can be tested without changing the system clock.
    """

    def __init__(
        self,
        *,
        limit: int = BLS_DAILY_REQUEST_LIMIT,
        state_path: Path | None = None,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        if limit < 1:
            raise ValueError("BLS request budget limit must be positive")
        self.limit = limit
        self.state_path = state_path
        self._today = today
        self._lock = threading.Lock()
        self._day: date | None = None
        self._count = 0

    def reserve(self, requests: int = 1) -> None:
        if requests < 1:
            raise ValueError("BLS request reservation must be positive")
        with self._lock:
            today = self._today()
            count = self._read_count(today)
            if count + requests > self.limit:
                raise BLSRequestBudgetExceeded(
                    f"BLS daily request budget exhausted ({count}/{self.limit}); "
                    "use the cached response or retry after the UTC day rolls over"
                )
            self._write_count(today, count + requests)

    def _read_count(self, today: date) -> int:
        if self.state_path is None:
            if self._day != today:
                self._day, self._count = today, 0
            return self._count
        if not self.state_path.exists():
            return 0
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return self.limit
            if payload.get("date") != today.isoformat():
                return 0
            count = int(payload.get("count", 0))
            return max(0, count)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            # A damaged local budget must fail closed rather than permit an
            # unbounded burst of provider requests.
            return self.limit

    def _write_count(self, today: date, count: int) -> None:
        if self.state_path is None:
            self._day, self._count = today, count
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"date": today.isoformat(), "count": count}, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)


class BLSAdapter:
    source_name = "bls"

    def __init__(
        self,
        *,
        http: ResilientHttpClient,
        history_start: date,
        request_budget: BLSRequestBudget | None = None,
    ) -> None:
        self._http = http
        self._history_start = history_start
        self._request_budget = request_budget or BLSRequestBudget()

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        del sector  # National macro series are shared across sectors.
        observations: list[Observation] = []
        latest_source: SourceRef | None = None
        for start_year, end_year in _year_windows(self._history_start.year, as_of_date.year):
            request_body = {
                "seriesid": list(SERIES),
                "startyear": str(start_year),
                "endyear": str(end_year),
            }
            # A cached response does not consume BLS's live request allowance.
            # Reserve immediately before a cache miss so a rejected request is
            # never dispatched after the cap has been reached.
            if not self._http.is_cached("POST", BLS_URL, body=request_body):
                self._request_budget.reserve()
            result = self._http.post_json(
                BLS_URL,
                idempotent=True,
                cache=True,
                json=request_body,
                # The keyless v1 endpoint returns JSON bytes under text/plain.
                allowed_content_types=("application/json", "text/plain"),
            )
            latest_source = result.source
            payload: dict[str, Any] = result.payload
            if payload.get("status") != "REQUEST_SUCCEEDED":
                raise ValueError(f"BLS request failed: {payload.get('message', [])}")
            for series in payload.get("Results", {}).get("series", []):
                series_id = str(series["seriesID"])
                if series_id not in SERIES:
                    continue
                series_key, unit = SERIES[series_id]
                for row in series.get("data", []):
                    period = str(row["period"])
                    if not period.startswith("M") or period == "M13":
                        continue
                    month = int(period[1:])
                    observed_on = date(int(row["year"]), month, 1)
                    if observed_on < self._history_start or observed_on > as_of_date:
                        continue
                    value = _optional_float(row.get("value"))
                    if value is None:
                        continue
                    observations.append(
                        Observation(
                            series_key=series_key,
                            observed_on=observed_on,
                            published_on=None,
                            value=value,
                            unit=unit,
                            source=result.source,
                        )
                    )
        if latest_source is None:
            raise ValueError("BLS history range produced no requests")
        observations.sort(key=lambda item: (item.observed_on, item.series_key))
        return SourceBatch(
            source_name=self.source_name,
            observations=tuple(observations),
            documents=(),
            source=latest_source,
            caveat=(
                "BLS v1 is keyless but limited to 25 requests per day and 10 years per request. "
                "The endpoint does not expose a per-observation release date or historical "
                "vintage, "
                "so published_on is null and the retrieval timestamp is the freshness marker. "
                "Published series may be revised; raw responses are retained and observations with "
                "unknown publication dates are excluded from historical forecast features."
            ),
        )


def _year_windows(start_year: int, end_year: int) -> tuple[tuple[int, int], ...]:
    if start_year > end_year:
        raise ValueError("BLS history start must not be after the as-of year")
    windows = []
    current = start_year
    while current <= end_year:
        window_end = min(current + 9, end_year)
        windows.append((current, window_end))
        current = window_end + 1
    return tuple(windows)


def _optional_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
