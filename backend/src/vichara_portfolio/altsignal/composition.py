from __future__ import annotations

from datetime import date

import httpx

from vichara_portfolio.altsignal.adapters.bls import BLSAdapter, BLSRequestBudget
from vichara_portfolio.altsignal.adapters.faiss import FaissRegulationRetriever
from vichara_portfolio.altsignal.adapters.federal_register import FederalRegisterAdapter
from vichara_portfolio.altsignal.adapters.fixture import (
    FixtureModelProvider,
    HashEmbeddingModel,
    fixture_adapters,
)
from vichara_portfolio.altsignal.adapters.mlflow import MlflowRunLogger
from vichara_portfolio.altsignal.adapters.treasury import TreasuryAuctionAdapter
from vichara_portfolio.altsignal.adapters.usaspending import USAspendingAdapter
from vichara_portfolio.altsignal.adapters.world_bank import WorldBankAdapter
from vichara_portfolio.altsignal.application import AltSignalApplication
from vichara_portfolio.altsignal.briefing import CitedBriefService
from vichara_portfolio.altsignal.evaluation import TorchObligationsEvaluator
from vichara_portfolio.model_gateway.ports import ModelProvider
from vichara_portfolio.settings import Settings
from vichara_portfolio.shared.db import make_engine, make_session_factory
from vichara_portfolio.shared.http import ResilientHttpClient


def build_altsignal_application(
    *, settings: Settings, model_provider: ModelProvider
) -> AltSignalApplication:
    """Production composition root; tests inject shallower adapters at the same seams."""
    client = httpx.Client(
        timeout=30.0,
        headers={"User-Agent": "AltSignal-AI/0.1 (local portfolio research tool)"},
    )
    history_start = date(2019, 1, 1)

    def resilient(source_name: str) -> ResilientHttpClient:
        return ResilientHttpClient(
            client,
            source_name=source_name,
            cache_root=settings.data_root / "altsignal" / "http-cache",
        )

    adapters = (
        fixture_adapters()
        if settings.altsignal_source_mode == "fixture"
        else (
            USAspendingAdapter(http=resilient("usaspending"), history_start=history_start),
            FederalRegisterAdapter(
                http=resilient("federal_register"), history_start=history_start
            ),
            BLSAdapter(
                http=resilient("bls"),
                history_start=history_start,
                request_budget=BLSRequestBudget(
                    state_path=settings.data_root / "altsignal" / "bls-request-budget.json"
                ),
            ),
            TreasuryAuctionAdapter(http=resilient("treasury"), history_start=history_start),
            WorldBankAdapter(http=resilient("world_bank")),
        )
    )
    evaluator = TorchObligationsEvaluator(
        artifact_root=settings.data_root / "altsignal" / "models",
        run_logger=MlflowRunLogger(
            tracking_root=settings.mlflow_root / "altsignal",
            experiment_name="altsignal-sector-demand",
        ),
    )
    brief_model = (
        FixtureModelProvider() if settings.altsignal_source_mode == "fixture" else model_provider
    )
    embedding_model = (
        HashEmbeddingModel() if settings.altsignal_source_mode == "fixture" else None
    )
    brief_service = CitedBriefService(
        model=brief_model,
        retriever=FaissRegulationRetriever(
            model=embedding_model,
            cache_folder=settings.data_root / ".cache" / "huggingface",
        ),
    )
    return AltSignalApplication(
        session_factory=make_session_factory(make_engine(settings.database_url)),
        adapters=adapters,
        evaluator=evaluator,
        brief_service=brief_service,
        snapshot_namespace=settings.altsignal_source_mode,
    )
