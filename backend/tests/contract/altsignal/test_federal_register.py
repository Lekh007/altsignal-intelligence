from datetime import date

import httpx

from vichara_portfolio.altsignal.adapters.federal_register import FederalRegisterAdapter
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.shared.http import ResilientHttpClient


def test_federal_register_fetches_search_results_and_full_text_links() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/documents.json":
            assert request.url.params["conditions[term]"] == "artificial intelligence"
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "count": 1,
                    "results": [
                        {
                            "title": "Artificial Intelligence Acquisition Policy",
                            "abstract": "A policy notice for federal AI acquisition.",
                            "document_number": "2026-12345",
                            "publication_date": "2026-08-12",
                            "html_url": "https://www.federalregister.gov/d/2026-12345",
                            "pdf_url": "https://www.govinfo.gov/2026-12345.pdf",
                        }
                    ],
                },
            )
        if request.url.path == "/documents/full_text/2026-12345.txt":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain; charset=utf-8"},
                text="Full Federal Register body with implementation details.",
            )
        assert request.url.path == "/api/v1/documents/2026-12345.json"
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "document_number": "2026-12345",
                "raw_text_url": (
                    "https://www.federalregister.gov/documents/full_text/2026-12345.txt"
                ),
                "body_html_url": (
                    "https://www.federalregister.gov/documents/full_text/2026-12345.html"
                ),
            },
        )

    client = httpx.Client(
        base_url="https://www.federalregister.gov",
        transport=httpx.MockTransport(handler),
    )
    adapter = FederalRegisterAdapter(
        http=ResilientHttpClient(client, source_name="federal_register"),
        history_start=date(2025, 1, 1),
        result_limit=100,
    )

    batch = adapter.fetch(
        sector=Sector(
            code="5415",
            name="Computer Systems Design and Related Services",
            regulatory_terms=("artificial intelligence",),
        ),
        as_of_date=date(2026, 8, 30),
    )

    assert len(batch.documents) == 1
    document = batch.documents[0]
    assert document.document_id == "2026-12345"
    assert document.text_url.endswith("2026-12345.txt")
    assert document.text == "Full Federal Register body with implementation details."
    assert document.pdf_url == "https://www.govinfo.gov/2026-12345.pdf"
    assert document.source.record_id == "2026-12345"
    assert document.source.source_url == document.html_url
    assert document.body_source is not None
    assert document.body_source.source_url == document.text_url
    assert document.body_source.record_id == "2026-12345"
    assert document.body_source.checksum is not None
    assert batch.observations == ()


def test_federal_register_strips_nul_bytes_from_fetched_body_text() -> None:
    """Regression for a live-measured bug (2026-08-31): NUL (0x00) is valid UTF-8,
    so decode(errors="replace") never touches it, but PostgreSQL's text columns
    reject it outright. Measured against real Federal Register full-text: ~10%
    of documents (19/195 across two realistic search terms) contain a literal
    NUL byte, and every one of them crashed the whole refresh - all five data
    sources share one persistence session, so a single bad document rolled back
    data already fetched successfully from the other four sources too."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/documents.json":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "results": [
                        {
                            "title": "Document with an embedded NUL byte",
                            "abstract": "A real Federal Register formatting artifact.",
                            "document_number": "2026-99999",
                            "publication_date": "2026-08-12",
                            "html_url": "https://www.federalregister.gov/d/2026-99999",
                            "pdf_url": "https://www.govinfo.gov/2026-99999.pdf",
                        }
                    ],
                },
            )
        if request.url.path == "/documents/full_text/2026-99999.txt":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain; charset=utf-8"},
                content=b"Body text with an embedded\x00NUL byte from the raw feed.",
            )
        assert request.url.path == "/api/v1/documents/2026-99999.json"
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "document_number": "2026-99999",
                "raw_text_url": (
                    "https://www.federalregister.gov/documents/full_text/2026-99999.txt"
                ),
            },
        )

    client = httpx.Client(
        base_url="https://www.federalregister.gov",
        transport=httpx.MockTransport(handler),
    )
    adapter = FederalRegisterAdapter(
        http=ResilientHttpClient(client, source_name="federal_register"),
        history_start=date(2025, 1, 1),
        result_limit=100,
    )

    batch = adapter.fetch(
        sector=Sector(
            code="5415",
            name="Computer Systems Design and Related Services",
            regulatory_terms=("nul byte test",),
        ),
        as_of_date=date(2026, 8, 30),
    )

    assert "\x00" not in batch.documents[0].text
    assert batch.documents[0].text == "Body text with an embeddedNUL byte from the raw feed."


def test_federal_register_merges_multiple_terms_and_deduplicates_documents() -> None:
    search_terms: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/documents.json":
            term = request.url.params["conditions[term]"]
            search_terms.append(term)
            rows = (
                [
                    {
                        "title": "AI procurement reporting",
                        "abstract": "AI procurement policy.",
                        "document_number": "2026-12345",
                        "publication_date": "2026-08-12",
                        "html_url": "https://www.federalregister.gov/d/2026-12345",
                        "pdf_url": "https://www.govinfo.gov/2026-12345.pdf",
                    }
                ]
                if term == "artificial intelligence"
                else [
                    {
                        "title": "Federal contracting guidance",
                        "abstract": "Contracting policy.",
                        "document_number": "2026-54321",
                        "publication_date": "2026-08-10",
                        "html_url": "https://www.federalregister.gov/d/2026-54321",
                        "pdf_url": None,
                    },
                    {
                        "title": "AI procurement reporting",
                        "abstract": "Duplicate result.",
                        "document_number": "2026-12345",
                        "publication_date": "2026-08-12",
                        "html_url": "https://www.federalregister.gov/d/2026-12345",
                        "pdf_url": "https://www.govinfo.gov/2026-12345.pdf",
                    },
                ]
            )
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"results": rows},
            )
        document_number = request.url.path.rsplit("/", 1)[-1].removesuffix(".json")
        assert document_number in {"2026-12345", "2026-54321"}
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"document_number": document_number},
        )

    client = httpx.Client(
        base_url="https://www.federalregister.gov",
        transport=httpx.MockTransport(handler),
    )
    adapter = FederalRegisterAdapter(
        http=ResilientHttpClient(client, source_name="federal_register"),
        history_start=date(2025, 1, 1),
        result_limit=100,
    )

    batch = adapter.fetch(
        sector=Sector(
            code="5415",
            name="Computer Systems Design and Related Services",
            regulatory_terms=("artificial intelligence", "federal contracts"),
        ),
        as_of_date=date(2026, 8, 30),
    )

    assert search_terms == ["artificial intelligence", "federal contracts"]
    assert [document.document_id for document in batch.documents] == [
        "2026-12345",
        "2026-54321",
    ]


def test_federal_register_uses_official_pdf_from_detail_when_search_row_omits_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/documents.json":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "results": [
                        {
                            "title": "AI acquisition rule",
                            "abstract": "A rule.",
                            "document_number": "2026-77777",
                            "publication_date": "2026-08-12",
                            "html_url": "https://www.federalregister.gov/d/2026-77777",
                        }
                    ]
                },
            )
        assert request.url.path == "/api/v1/documents/2026-77777.json"
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "pdf_url": "https://www.govinfo.gov/2026-77777.pdf",
                "raw_text_url": None,
            },
        )

    client = httpx.Client(
        base_url="https://www.federalregister.gov",
        transport=httpx.MockTransport(handler),
    )
    adapter = FederalRegisterAdapter(
        http=ResilientHttpClient(client, source_name="federal_register"),
        history_start=date(2026, 1, 1),
    )

    batch = adapter.fetch(
        sector=Sector(code="5415", name="Computer Systems Design"),
        as_of_date=date(2026, 8, 30),
    )

    assert batch.documents[0].pdf_url == "https://www.govinfo.gov/2026-77777.pdf"
