"""Secret-free, local-first AltSignal application settings.

Design constraints (see docs/plans/design.md section 2, "Locked constraints"):
  - no paid API keys - there is deliberately no field for FRED or any hosted LLM
    provider (OpenAI, Anthropic, Gemini, ...);
  - every large data path resolves under the repository root on D:;
  - all configured data sources are public and keyless;
  - hosted model-provider credentials are deliberately unsupported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DATA_ROOT = REPO_ROOT / ".data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_root: Path = _DEFAULT_DATA_ROOT
    raw_root: Path = _DEFAULT_DATA_ROOT / "raw"
    faiss_root: Path = _DEFAULT_DATA_ROOT / "faiss"
    mlflow_root: Path = _DEFAULT_DATA_ROOT / "mlflow"

    # Port 55433 avoids colliding with a host PostgreSQL installation.
    database_url: str = "postgresql+psycopg://vichara:vichara@localhost:55433/vichara"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.1:8b"
    model_provider: Literal["deterministic", "ollama"] = "ollama"
    altsignal_source_mode: Literal["live", "fixture"] = "live"

    external_network_enabled: bool = False

    def model_post_init(self, __context: object) -> None:
        for field_name in ("data_root", "raw_root", "faiss_root", "mlflow_root"):
            resolved = getattr(self, field_name).resolve()
            object.__setattr__(self, field_name, resolved)
            if not resolved.is_relative_to(REPO_ROOT):
                raise ValueError(f"{field_name}={resolved} must resolve under {REPO_ROOT}")
