"""Deterministic, network-free AltSignal source fixtures.

The fixture path mirrors the five live adapter contracts and is intentionally
kept in the adapter layer. It lets a reviewer run refresh -> evaluate -> brief
from a clean laptop without downloading a model or relying on an API key.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import TypeVar

import numpy as np
from pydantic import BaseModel

from vichara_portfolio.altsignal.briefing import BriefClaimDraft, BriefDraft
from vichara_portfolio.altsignal.domain import (
    Observation,
    RegulatoryDocument,
    Sector,
    SourceBatch,
)
from vichara_portfolio.altsignal.ports import SourceAdapter
from vichara_portfolio.model_gateway.ports import (
    GenerateResult,
    ModelInfo,
    StructuredGenerateResult,
)
from vichara_portfolio.shared.provenance import SourceRef

TModel = TypeVar("TModel", bound=BaseModel)


class FixtureSourceAdapter:
    """SourceAdapter wrapper for a deterministic fixture builder."""

    def __init__(
        self,
        *,
        name: str,
        builder: Callable[[Sector, date], SourceBatch],
    ) -> None:
        self._name = name
        self._builder = builder

    @property
    def source_name(self) -> str:
        return self._name

    def fetch(self, *, sector: Sector, as_of_date: date) -> SourceBatch:
        return self._builder(sector, as_of_date)


class FixtureModelProvider:
    """Deterministic structured provider used only when fixture mode is explicit."""

    def health(self) -> bool:
        return True

    def model_info(self) -> ModelInfo:
        return ModelInfo(provider_name="fixture", model_name="altsignal-demo")

    def generate(
        self, prompt: str, *, temperature: float = 0.0, timeout_seconds: float = 60.0
    ) -> GenerateResult:
        del prompt, temperature, timeout_seconds
        return GenerateResult(
            text="A deterministic local surveillance brief.",
            model=self.model_info(),
            latency_seconds=0.0,
        )

    def structured_generate(
        self,
        prompt: str,
        *,
        schema: type[TModel],
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
    ) -> StructuredGenerateResult[TModel]:
        del temperature, timeout_seconds
        signal_id = next(iter(re.findall(r"\[(signal-\d+)\]", prompt)), "signal-1")
        regulation_id = next(iter(re.findall(r"\[(regulation-\d+)\]", prompt)), signal_id)
        draft = BriefDraft(
            title="AltSignal fixture surveillance brief",
            claims=(
                BriefClaimDraft(
                    text="The fixture refresh produced a sector signal.",
                    citation_ids=(signal_id,),
                ),
            ),
            evidence=(
                BriefClaimDraft(
                    text="The Federal Register fixture contains a relevant policy document.",
                    citation_ids=(regulation_id,),
                ),
            ),
            counter_evidence=(
                BriefClaimDraft(
                    text="The fixture does not establish a causal investment outcome.",
                    citation_ids=(regulation_id,),
                ),
            ),
            thesis=(
                "Use the signals to prioritize follow-up research; do not make portfolio "
                "decisions from this fixture."
            ),
            thesis_citation_ids=(signal_id,),
            model_signal_citation_ids=("model-1",),
            conclusion_citation_ids=(regulation_id,),
            conclusion="This is a reproducible surveillance brief, not investment advice.",
        )
        value = schema.model_validate(draft.model_dump())
        return StructuredGenerateResult(
            value=value,
            model=self.model_info(),
            latency_seconds=0.0,
            raw_text=value.model_dump_json(),
        )


class HashEmbeddingModel:
    """Tiny deterministic embedding model for a completely offline fixture run.

    This is deliberately not presented as a semantic production embedding model. It
    only gives FAISS a stable, dependency-free vector space for acceptance tests and
    local demos when the Hugging Face BGE model has not been downloaded yet.
    """

    dimension = 32
    version = "sha256-token-hash-32"

    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
    ) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype="float32")
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.sha256(token.encode()).digest()
                index = int.from_bytes(digest[:2], "big") % self.dimension
                vectors[row, index] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-12)
        return vectors if convert_to_numpy else vectors

    def get_embedding_dimension(self) -> int:
        return self.dimension


def fixture_adapters() -> tuple[SourceAdapter, ...]:
    """Return all five source adapters used by the offline acceptance flow."""

    return (
        FixtureSourceAdapter(name="usaspending", builder=_usaspending),
        FixtureSourceAdapter(name="federal_register", builder=_federal_register),
        FixtureSourceAdapter(name="bls", builder=_bls),
        FixtureSourceAdapter(name="treasury", builder=_treasury),
        FixtureSourceAdapter(name="world_bank", builder=_world_bank),
    )


def _usaspending(sector: Sector, as_of_date: date) -> SourceBatch:
    dates = _monthly_dates(as_of_date, count=60)
    source = _source(
        "usaspending",
        "https://api.usaspending.gov/api/v2/search/spending_over_time/",
        record_id=sector.code,
        field_path="results[*].aggregated_amount",
    )
    observations = tuple(
        Observation(
            series_key=f"usaspending.{sector.code}.obligations",
            observed_on=observed_on,
            published_on=min(observed_on + timedelta(days=7), as_of_date),
            value=1_000_000 + (index * 24_000) + ((index % 6) * 35_000),
            unit="USD obligated",
            source=source,
        )
        for index, observed_on in enumerate(dates)
    )
    return SourceBatch(
        source_name="usaspending",
        observations=observations,
        documents=(),
        source=source,
        caveat="Fixture data models monthly reporting revisions; values are illustrative only.",
    )


def _federal_register(sector: Sector, as_of_date: date) -> SourceBatch:
    source = _source(
        "federal_register",
        "https://www.federalregister.gov/api/v1/documents.json",
    )
    documents = tuple(
        RegulatoryDocument(
            document_id=f"fixture-{index}",
            title=title,
            published_on=as_of_date - timedelta(days=14 * index + 3),
            abstract=abstract,
            text_url=f"https://www.federalregister.gov/fixture/{index}.txt",
            html_url=f"https://www.federalregister.gov/fixture/{index}",
            pdf_url=f"https://www.govinfo.gov/content/pkg/FR-{index}/pdf/fixture.pdf",
            source=SourceRef(
                source_name=source.source_name,
                source_url=f"https://www.federalregister.gov/fixture/{index}",
                retrieved_at=source.retrieved_at,
                record_id=f"fixture-{index}",
                field_path="document",
            ),
            text=(
                f"Full text fixture for {title}. {abstract} The complete notice explains "
                "implementation controls and reporting scope for analyst retrieval."
            ),
        )
        for index, (title, abstract) in enumerate(
            (
                (
                    f"AI procurement reporting for {sector.name}",
                    "The agency proposed reporting requirements for AI procurement "
                    "and contract risk.",
                ),
                (
                    f"Federal contracting guidance for {sector.name}",
                    "The notice describes implementation timing and public-sector "
                    "technology controls.",
                ),
            ),
            start=1,
        )
    )
    return SourceBatch(
        source_name="federal_register",
        observations=(),
        documents=documents,
        source=source,
        caveat="Fixture regulatory documents are synthetic and never support a legal conclusion.",
    )


def _bls(sector: Sector, as_of_date: date) -> SourceBatch:
    del sector
    dates = _monthly_dates(as_of_date, count=60)
    source = _source("bls", "https://api.bls.gov/publicAPI/v1/timeseries/data/")
    definitions = (
        ("bls.cpi_all_urban", "index 1982-84=100", 300.0, 0.25),
        ("bls.unemployment_rate", "percent", 4.2, 0.01),
        ("bls.nonfarm_payroll", "thousands of persons", 155_000.0, 75.0),
    )
    observations_list: list[Observation] = []
    for key, unit, base, slope in definitions:
        for index, observed_on in enumerate(dates):
            published_on = observed_on + timedelta(days=14)
            if published_on > as_of_date:
                continue
            observations_list.append(
                Observation(
                    series_key=key,
                    observed_on=observed_on,
                    published_on=published_on,
                    value=base + (index * slope),
                    unit=unit,
                    source=source,
                )
            )
    observations = tuple(observations_list)
    return SourceBatch(
        source_name="bls",
        observations=observations,
        documents=(),
        source=source,
        caveat="Fixture BLS values are deterministic macro context, not official estimates.",
    )


def _treasury(sector: Sector, as_of_date: date) -> SourceBatch:
    del sector
    dates = _monthly_dates(as_of_date, count=60)
    source = _source(
        "treasury",
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query",
    )
    observations = tuple(
        Observation(
            series_key="treasury.10y_auction_high_yield",
            observed_on=observed_on,
            published_on=observed_on,
            value=3.5 + (index % 10) * 0.04,
            unit="percent",
            source=source,
        )
        for index, observed_on in enumerate(dates)
    )
    return SourceBatch(
        source_name="treasury",
        observations=observations,
        documents=(),
        source=source,
        caveat="Fixture auction yields are market-rate context, not a trading target.",
    )


def _world_bank(sector: Sector, as_of_date: date) -> SourceBatch:
    del sector
    source = _source("world_bank", "https://api.worldbank.org/v2/country/IND;USA/indicator")
    observations = tuple(
        Observation(
            series_key=f"world_bank.{country}.{indicator}",
            observed_on=date(year, 12, 31),
            published_on=None,
            value=value,
            unit="percent annual",
            source=source,
        )
        for country, indicator, value in (
            ("IND", "gdp_growth", 6.2),
            ("USA", "gdp_growth", 2.4),
            ("IND", "inflation", 4.8),
            ("USA", "inflation", 3.1),
        )
        for year in range(as_of_date.year - 2, as_of_date.year + 1)
        if date(year, 12, 31) <= as_of_date
    )
    return SourceBatch(
        source_name="world_bank",
        observations=observations,
        documents=(),
        source=source,
        caveat=(
            "World Bank fixture values are annual comparative context and excluded from "
            "the forecast."
        ),
    )


def _monthly_dates(as_of_date: date, *, count: int) -> tuple[date, ...]:
    end = date(as_of_date.year, as_of_date.month, 1)
    year, month = end.year, end.month
    values: list[date] = []
    for _ in range(count):
        values.append(date(year, month, 1))
        month -= 1
        if month == 0:
            year -= 1
            month = 12
    return tuple(reversed(values))


def _source(
    source_name: str,
    source_url: str,
    *,
    record_id: str | None = None,
    field_path: str | None = None,
) -> SourceRef:
    retrieved_at = datetime(2026, 8, 30, 12, 0, tzinfo=UTC)
    checksum = hashlib.sha256(f"{source_name}:{source_url}".encode()).hexdigest()
    return SourceRef(
        source_name=source_name,
        source_url=source_url,
        retrieved_at=retrieved_at,
        checksum=checksum,
        record_id=record_id,
        field_path=field_path,
    )
