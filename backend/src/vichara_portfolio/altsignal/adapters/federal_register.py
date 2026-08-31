from __future__ import annotations

from datetime import date
from typing import Any
from urllib.parse import urlencode

import httpx

from vichara_portfolio.altsignal.domain import RegulatoryDocument, Sector, SourceBatch
from vichara_portfolio.shared.http import (
    ContentTypeError,
    ResilientHttpClient,
    RetriesExhaustedError,
)
from vichara_portfolio.shared.provenance import SourceRef

SEARCH_URL = "https://www.federalregister.gov/api/v1/documents.json"
DETAIL_URL = "https://www.federalregister.gov/api/v1/documents/{document_number}.json"
MAX_BODY_TEXT_CHARS = 12_000


class FederalRegisterAdapter:
    source_name = "federal_register"

    def __init__(
        self,
        *,
        http: ResilientHttpClient,
        history_start: date,
        result_limit: int = 100,
    ) -> None:
        self._http = http
        self._history_start = history_start
        self._result_limit = result_limit

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        terms = tuple(
            dict.fromkeys(term.strip() for term in sector.regulatory_terms if term.strip())
        )
        if not terms:
            terms = (sector.name,)
        rows_by_id: dict[str, dict[str, Any]] = {}
        latest_source: SourceRef | None = None
        for term in terms:
            query = urlencode(
                {
                    "per_page": self._result_limit,
                    "order": "newest",
                    "conditions[term]": term,
                    "conditions[publication_date][gte]": self._history_start.isoformat(),
                    "conditions[publication_date][lte]": as_of_date.isoformat(),
                }
            )
            search = self._http.get_json(f"{SEARCH_URL}?{query}", cache=True)
            latest_source = search.source
            payload: dict[str, Any] = search.payload
            if not isinstance(payload, dict):
                raise ValueError("Federal Register search response must be a JSON object")
            for row in payload.get("results", []):
                if not isinstance(row, dict):
                    continue
                document_number = _optional_string(row.get("document_number"))
                publication_date = _parse_date(row.get("publication_date"))
                # The API query is bounded, but keep the temporal invariant at
                # the adapter boundary in case an upstream endpoint ignores a
                # condition or returns a malformed page.
                if (
                    document_number
                    and publication_date is not None
                    and self._history_start <= publication_date <= as_of_date
                ):
                    rows_by_id.setdefault(document_number, row)
        if latest_source is None:  # pragma: no cover - terms is always non-empty
            raise ValueError("Federal Register search produced no requests")
        documents = []
        body_failures = 0
        rows = sorted(
            rows_by_id.values(),
            key=lambda row: (
                str(row.get("publication_date", "")),
                str(row.get("document_number", "")),
            ),
            reverse=True,
        )
        for row in rows:
            document_number = str(row["document_number"])
            detail = self._http.get_json(
                DETAIL_URL.format(document_number=document_number),
                record_id=document_number,
                cache=True,
            )
            detail_payload: dict[str, Any] = detail.payload
            if not isinstance(detail_payload, dict):
                raise ValueError(
                    f"Federal Register detail response for {document_number} "
                    "must be a JSON object"
                )
            html_url = str(row["html_url"])
            text_url = _optional_string(detail_payload.get("raw_text_url"))
            pdf_url = _optional_string(row.get("pdf_url")) or _optional_string(
                detail_payload.get("pdf_url")
            )
            body_text, body_source = _fetch_body_text(
                self._http,
                text_url=text_url,
                record_id=document_number,
            )
            if text_url and not body_text:
                body_failures += 1
            documents.append(
                RegulatoryDocument(
                    document_id=document_number,
                    title=str(row["title"]),
                    published_on=date.fromisoformat(str(row["publication_date"])),
                    abstract=str(row.get("abstract") or ""),
                    text_url=text_url,
                    html_url=html_url,
                    pdf_url=pdf_url,
                    # A citation should open the human-readable Federal Register
                    # document, while the detail endpoint remains the retrieval
                    # request that supplied the metadata and raw-text link.
                    source=SourceRef(
                        source_name=detail.source.source_name,
                        source_url=html_url,
                        retrieved_at=detail.source.retrieved_at,
                        record_id=document_number,
                        field_path="document",
                    ),
                    text=body_text,
                    body_source=body_source,
                )
            )
        return SourceBatch(
            source_name=self.source_name,
            observations=(),
            documents=tuple(documents),
            source=latest_source,
            caveat=(
                "FederalRegister.gov is an informational rendition; legal reliance should "
                "use the linked official GovInfo PDF. Each configured term is bounded to the "
                f"first {self._result_limit} results; additional pages are not fetched. "
                f"{body_failures} raw body fetches were unavailable; title and abstract remain "
                "available for retrieval."
            ),
        )


def _fetch_body_text(
    http: ResilientHttpClient,
    *,
    text_url: str | None,
    record_id: str,
) -> tuple[str, SourceRef | None]:
    if not text_url:
        return "", None
    try:
        result = http.get_bytes(
            text_url,
            record_id=record_id,
            allowed_content_types=("text/plain", "text/html", "application/octet-stream"),
            immutable=True,
            cache=True,
        )
    except (
        httpx.HTTPError,
        ContentTypeError,
        RetriesExhaustedError,
        OSError,
        ValueError,
    ):
        return "", None
    # NUL (0x00) is valid UTF-8, so errors="replace" never touches it, but
    # PostgreSQL's text type rejects it outright. Measured live against real
    # Federal Register full-text (2026-08-31): ~10% of documents (19/195 across
    # two realistic search terms) contain a literal NUL byte, and every one of
    # them crashed the whole refresh - all five sources share one session, so a
    # single bad document rolled back data that had already been fetched
    # successfully from USAspending, BLS, Treasury and World Bank too.
    text = bytes(result.payload).decode("utf-8", errors="replace").replace("\x00", "")
    return (text[:MAX_BODY_TEXT_CHARS], result.source)


def _optional_string(value: object) -> str | None:
    return str(value) if value else None


def _parse_date(value: object) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
