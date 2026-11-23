"""Project paths and settings. Override any path with an AE_* environment variable."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AE_", env_file=".env", extra="ignore", populate_by_name=True
    )

    data_dir: Path = PROJECT_ROOT / "data"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    docs_dir: Path = PROJECT_ROOT / "docs"
    seed: int = 42
    # PyTorch device: auto (CUDA > MPS > CPU), cpu, mps or cuda. `ae bench-mlp` says which is faster.
    device: str = "auto"
    # Day 7: sentence-transformers model for the ATT&CK embedding fallback (runs locally on CPU)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Day 8: local LLM. Read from OLLAMA_HOST / OLLAMA_MODEL (as in .env.example) or AE_OLLAMA_*.
    ollama_host: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("AE_OLLAMA_HOST", "OLLAMA_HOST"),
    )
    ollama_model: str = Field(
        default="qwen2.5:7b-instruct",
        validation_alias=AliasChoices("AE_OLLAMA_MODEL", "OLLAMA_MODEL"),
    )
    llm_temperature: float = 0.1

    # Day 10: pseudonymisation and the vault. FERNET_KEY may list several keys (comma-separated):
    # the first encrypts, all decrypt (rotation). Retention applies to explanations and the vault.
    fernet_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AE_FERNET_KEY", "FERNET_KEY")
    )
    pseudonymiser_backend: Literal["presidio", "regex"] = "presidio"
    retention_days: int = Field(default=30, ge=1)

    # Day 11: database and API. Tests and the no-Docker quick start use SQLite.
    database_url: str = Field(
        default=f"sqlite:///{PROJECT_ROOT / 'data' / 'app.db'}",
        validation_alias=AliasChoices("AE_DATABASE_URL", "DATABASE_URL"),
    )
    jwt_secret: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AE_JWT_SECRET", "JWT_SECRET")
    )
    jwt_issuer: str = Field(
        default="alert-explainer", validation_alias=AliasChoices("AE_JWT_ISSUER", "JWT_ISSUER")
    )
    jwt_audience: str = Field(
        default="alert-explainer-ui",
        validation_alias=AliasChoices("AE_JWT_AUDIENCE", "JWT_AUDIENCE"),
    )
    jwt_expire_minutes: int = Field(default=20, ge=1, le=60)
    cors_origins: list[str] = ["http://localhost:8501"]  # the Streamlit dashboard (Day 13)
    rate_limit_login: str = "5/minute"
    rate_limit_explain: str = "10/minute"
    rate_limit_detect: str = "30/minute"
    max_upload_bytes: int = 5 * 1024 * 1024
    max_flows_per_request: int = 1000
    explain_llm: Literal["ollama", "none"] = "ollama"  # none = template explanations only
    explain_wait_seconds: float = 2.0  # wait for the single LLM slot, then answer 503
    api_docs: bool = True  # /docs and /openapi.json; switch off outside development
    detector: Literal["lgbm", "mlp"] = "lgbm"
    # Day 13: password for the `ae seed-demo` users. Read from .env like the other secrets.
    demo_password: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AE_DEMO_PASSWORD", "DEMO_PASSWORD")
    )
    api_embedder: Literal["minilm", "tfidf", "none"] = "minilm"  # ATT&CK fallback retrieval

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def attack_dir(self) -> Path:
        return self.data_dir / "attack"

    @property
    def explanations_dir(self) -> Path:
        return self.data_dir / "explanations"


def get_settings() -> Settings:
    return Settings()
