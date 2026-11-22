"""Everything the API needs, built once per app: database, vault, pseudonymiser, detector and
explainer. Heavy parts (LightGBM/PyTorch, spaCy, the ATT&CK KB, the LLM client) load on first
use, so ``/health`` and the auth endpoints start instantly and tests can swap any part.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from alert_explainer.api.auth import TokenConfig, check_secret
from alert_explainer.config import Settings
from alert_explainer.db import make_engine, session_factory
from alert_explainer.privacy.pseudonymise import Pseudonymiser, TokenMap
from alert_explainer.privacy.vault import Vault

if TYPE_CHECKING:
    import polars as pl

    from alert_explainer.data.inventory import Inventory
    from alert_explainer.explain.explainer import Explainer
    from alert_explainer.explain.schemas import Alert


logger = logging.getLogger(__name__)


class ServiceUnavailable(RuntimeError):
    """A component is not set up (no model, no KB…); the API answers 503 with this message."""


class DetectionService(Protocol):
    features: list[str]
    version: str

    def detect(self, rows: pl.DataFrame) -> list[Alert]: ...


class BuilderDetection:
    """The Day 6 ``AlertBuilder`` behind the API (loads the saved detector once)."""

    def __init__(self, s: Settings, inventory: Inventory) -> None:
        from alert_explainer.detect.alerts import AlertBuilder
        from alert_explainer.detect.attribution import BenignReference
        from alert_explainer.detect.detectors import load_detector

        ref_path = s.models_dir / "benign_reference.npz"
        if not ref_path.exists():
            raise ServiceUnavailable(
                f"{ref_path} missing; run `uv run ae build-alerts --model {s.detector}` once"
            )
        reference = BenignReference.load(ref_path)
        try:
            detector = load_detector(s.detector, s.models_dir, reference)
        except FileNotFoundError as e:
            raise ServiceUnavailable(f"detector {s.detector!r} not trained: {e}") from e
        self.builder = AlertBuilder(detector, inventory, reference)
        self.features = list(detector.features)
        self.version = detector.version

    def detect(self, rows: pl.DataFrame) -> list[Alert]:
        return self.builder.build(rows)


@dataclass
class Services:
    settings: Settings
    engine: Engine
    sessions: sessionmaker[Session]
    vault: Vault
    tokens: TokenMap
    token_config: TokenConfig
    llm_slot: threading.Semaphore = field(default_factory=lambda: threading.Semaphore(1))
    # factories, replaceable in tests
    inventory_factory: Callable[[], Inventory | None] | None = None
    detection_factory: Callable[[Services], DetectionService] | None = None
    explainer_factory: Callable[[Services], Explainer] | None = None
    _cache: dict[str, Any] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def _get(self, name: str, build: Callable[[], Any]) -> Any:
        with self._lock:
            if name not in self._cache:
                self._cache[name] = build()
            return self._cache[name]

    @property
    def inventory(self) -> Inventory | None:
        def build() -> Inventory | None:
            if self.inventory_factory is not None:
                return self.inventory_factory()
            from alert_explainer.data.inventory import Inventory

            path = self.settings.data_dir / "inventory.csv"
            return Inventory.load(path) if path.exists() else None

        return self._get("inventory", build)

    @property
    def pseudonymiser(self) -> Pseudonymiser:
        return self._get(
            "pseudonymiser",
            lambda: Pseudonymiser(
                self.tokens,
                inventory=self.inventory,
                backend=self.settings.pseudonymiser_backend,
            ),
        )

    @property
    def detection(self) -> DetectionService:
        def build() -> DetectionService:
            if self.detection_factory is not None:
                return self.detection_factory(self)
            if self.inventory is None:
                raise ServiceUnavailable("data/inventory.csv missing; run `uv run ae inventory`")
            return BuilderDetection(self.settings, self.inventory)

        return self._get("detection", build)

    @property
    def explainer(self) -> Explainer:
        def build() -> Explainer:
            if self.explainer_factory is not None:
                return self.explainer_factory(self)
            return default_explainer(self)

        return self._get("explainer", build)


def default_explainer(svc: Services) -> Explainer:
    from alert_explainer.explain.attack_kb import load_kb
    from alert_explainer.explain.explainer import Explainer
    from alert_explainer.explain.llm import LLMClient, OllamaClient
    from alert_explainer.explain.retrieve import Retriever, TechniqueIndex, make_embedder

    s = svc.settings
    try:
        kb = load_kb(s.attack_dir)
    except FileNotFoundError as e:
        raise ServiceUnavailable(str(e)) from e
    llm: LLMClient | None = None
    if s.explain_llm == "ollama":
        # No startup check: if Ollama is down, the explainer records the error and shows the
        # template, so the API always answers with a correct explanation.
        llm = OllamaClient(s.ollama_host, s.ollama_model, s.llm_temperature, s.seed, timeout=180)
    index = None
    if s.api_embedder != "none":
        try:
            index = TechniqueIndex(
                kb, make_embedder(s.api_embedder, kb, s.embedding_model), s.attack_dir
            )
        except Exception:
            logger.warning("embedder %s unavailable; using TF-IDF", s.api_embedder)
            index = TechniqueIndex(kb, make_embedder("tfidf", kb), s.attack_dir)
    return Explainer(kb, llm, retriever=Retriever(kb, index), tokens=svc.pseudonymiser)


def build_services(s: Settings, engine: Engine | None = None) -> Services:
    """Fails fast on missing or placeholder secrets: the API never starts half-secured."""
    token_config = TokenConfig(
        secret=check_secret(s.jwt_secret.get_secret_value()),
        issuer=s.jwt_issuer,
        audience=s.jwt_audience,
        expire_minutes=s.jwt_expire_minutes,
    )
    if s.database_url.startswith("sqlite:///") and not s.database_url.endswith(":memory:"):
        Path(s.database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = engine or make_engine(s.database_url)
    sessions = session_factory(engine)
    vault = Vault(sessions, s.fernet_key.get_secret_value())
    return Services(
        settings=s,
        engine=engine,
        sessions=sessions,
        vault=vault,
        tokens=TokenMap(store=vault),
        token_config=token_config,
    )
