"""FastAPI app factory for the standalone AltSignal application."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from vichara_portfolio.altsignal.api import AltSignalApplicationPort
from vichara_portfolio.altsignal.api import router as altsignal_router
from vichara_portfolio.altsignal.composition import build_altsignal_application
from vichara_portfolio.model_gateway.deterministic import DeterministicProvider
from vichara_portfolio.model_gateway.ollama import OllamaProvider
from vichara_portfolio.model_gateway.ports import ModelProvider
from vichara_portfolio.settings import Settings
from vichara_portfolio.shared.db import make_engine


def _default_model_provider(settings: Settings) -> ModelProvider:
    if settings.model_provider == "deterministic":
        return DeterministicProvider()
    return OllamaProvider(base_url=settings.ollama_base_url, model=settings.ollama_model)


def create_app(
    *,
    settings: Settings | None = None,
    model_provider: ModelProvider | None = None,
    altsignal_application: AltSignalApplicationPort | None = None,
) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="AltSignal Intelligence API")

    # Local portfolio demo only - the frontend dev server (Vite) runs on a
    # different origin/port than this API, so the browser needs an explicit
    # CORS allow. No cookies/credentials are used, so allow_credentials
    # stays at its default False.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = settings
    resolved_model_provider = model_provider or _default_model_provider(settings)
    app.state.model_provider = resolved_model_provider
    app.state.altsignal_application = altsignal_application or build_altsignal_application(
        settings=settings,
        model_provider=resolved_model_provider,
    )

    app.include_router(altsignal_router)

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready")
    def health_ready() -> dict[str, str]:
        try:
            engine = make_engine(settings.database_url)
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"database not ready: {exc}") from exc
        return {"status": "ready"}

    return app


app = create_app()
