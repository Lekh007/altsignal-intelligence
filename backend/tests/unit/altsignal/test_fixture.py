from datetime import date

from vichara_portfolio.altsignal.adapters.fixture import (
    FixtureModelProvider,
    HashEmbeddingModel,
    fixture_adapters,
)
from vichara_portfolio.altsignal.composition import build_altsignal_application
from vichara_portfolio.altsignal.domain import Sector
from vichara_portfolio.settings import Settings


def test_fixture_adapters_cover_the_complete_offline_cycle() -> None:
    sector = Sector(code="5415", name="Computer Systems Design")
    batches = tuple(
        adapter.fetch(sector=sector, as_of_date=date(2026, 8, 30))
        for adapter in fixture_adapters()
    )

    assert {batch.source_name for batch in batches} == {
        "usaspending",
        "federal_register",
        "bls",
        "treasury",
        "world_bank",
    }
    spending = next(batch for batch in batches if batch.source_name == "usaspending")
    register = next(batch for batch in batches if batch.source_name == "federal_register")
    assert len(spending.observations) == 60
    assert len(register.documents) == 2
    assert all(document.text for document in register.documents)
    assert all(batch.source.checksum for batch in batches)


def test_fixture_bls_respects_an_early_month_as_of_date() -> None:
    as_of_date = date(2026, 8, 10)
    bls = next(adapter for adapter in fixture_adapters() if adapter.source_name == "bls")

    batch = bls.fetch(
        sector=Sector(code="5415", name="Computer Systems Design"),
        as_of_date=as_of_date,
    )

    assert batch.observations
    assert all(
        observation.published_on is not None
        and observation.published_on <= as_of_date
        for observation in batch.observations
    )
    assert max(observation.observed_on for observation in batch.observations) == date(2026, 7, 1)


def test_fixture_embedding_model_is_deterministic_and_local() -> None:
    model = HashEmbeddingModel()

    first = model.encode(
        ["AI procurement", "federal contracts"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    second = model.encode(
        ["AI procurement", "federal contracts"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    assert model.version == "sha256-token-hash-32"
    assert model.get_embedding_dimension() == 32
    assert (first == second).all()


def test_fixture_composition_injects_local_embedding_model() -> None:
    settings = Settings(
        _env_file=None,
        sec_user_agent="AltSignal-test/0.1 (test@example.com)",
        jwt_secret="test-secret",
        altsignal_source_mode="fixture",
    )

    application = build_altsignal_application(
        settings=settings,
        model_provider=FixtureModelProvider(),
    )

    retriever = application._brief_service._retriever  # type: ignore[attr-defined]
    assert isinstance(retriever._model, HashEmbeddingModel)  # type: ignore[attr-defined]
    assert retriever.version == "faiss-cosine/sha256-token-hash-32"
