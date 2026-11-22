"""Project paths and settings. Override any path with an AE_* environment variable."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AE_", env_file=".env", extra="ignore")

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
