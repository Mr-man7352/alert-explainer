"""API test fixtures: an app on in-memory SQLite with one user per role, a fake detector and the
mini ATT&CK KB with a fake LLM. Nothing is downloaded and no model runs."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from alert_explainer.api.auth import hash_password
from alert_explainer.api.main import create_app
from alert_explainer.api.models import User
from alert_explainer.api.services import Services, build_services
from alert_explainer.api.store import store_alert
from alert_explainer.config import Settings
from alert_explainer.data.inventory import build_inventory
from alert_explainer.db import create_all, make_engine, session_scope
from alert_explainer.explain.explainer import Explainer
from alert_explainer.explain.llm import LLMClient
from alert_explainer.explain.schemas import Alert
from tests.unit.explain_fixtures import FakeLLM, _alert, make_kb

PASSWORD = "correct horse battery staple"
ROLES = ("viewer", "analyst", "admin")
INVENTORY = build_inventory(["192.168.10.50", "192.168.10.8", "192.168.10.9"], seed=5)
WEB = INVENTORY.get("192.168.10.50")
FEATURES = ["Destination Port", "Flow Duration"]
assert WEB is not None


def make_settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "sqlite://",
        "jwt_secret": "test-secret-" + "x" * 60,
        "fernet_key": Fernet.generate_key().decode(),
        "pseudonymiser_backend": "regex",
        "explain_llm": "none",
        "rate_limit_login": "1000/minute",
        "rate_limit_explain": "1000/minute",
        "rate_limit_detect": "1000/minute",
        "explain_wait_seconds": 0.2,
        "max_upload_bytes": 200_000,
        "max_flows_per_request": 50,
    }
    base.update(kw)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


@dataclass
class FakeDetection:
    """Flags every flow whose Flow Duration is below 100 as a PortScan on its destination."""

    features: list[str] = field(default_factory=lambda: list(FEATURES))
    version: str = "fake-detector-1"

    def detect(self, rows: pl.DataFrame) -> list[Alert]:
        out = []
        for r in rows.to_dicts():
            if r["Flow Duration"] >= 100:
                continue
            dst = INVENTORY.get(r["Destination IP"])
            out.append(
                _alert(
                    "PortScan",
                    alert_id=f"a-{int(r['row_id']):07d}",
                    src_ip=r["Source IP"],
                    dst_ip=r["Destination IP"],
                    dst_port=int(r["Destination Port"]),
                    dst_host=dst.hostname if dst else None,
                    dst_owner=dst.owner_username if dst else None,
                    provenance={"row_id": int(r["row_id"]), "flow_id": r.get("Flow ID")},
                )
            )
        return out


@dataclass
class Api:
    client: TestClient
    services: Services
    llm_holder: dict[str, LLMClient | None]
    _tokens: dict[str, str] = field(default_factory=dict)

    def token(self, role: str) -> str:
        if role not in self._tokens:
            r = self.client.post("/auth/token", data={"username": role, "password": PASSWORD})
            assert r.status_code == 200, r.text
            self._tokens[role] = r.json()["access_token"]
        return self._tokens[role]

    def headers(self, role: str | None) -> dict[str, str]:
        return {} if role is None else {"Authorization": f"Bearer {self.token(role)}"}

    def request(self, method: str, path: str, role: str | None = None, **kw: Any) -> Any:
        headers = {**self.headers(role), **kw.pop("headers", {})}
        return self.client.request(method, path, headers=headers, **kw)

    def get(self, path: str, role: str | None = None, **kw: Any) -> Any:
        return self.request("GET", path, role, **kw)

    def post(self, path: str, role: str | None = None, **kw: Any) -> Any:
        return self.request("POST", path, role, **kw)

    def patch(self, path: str, role: str | None = None, **kw: Any) -> Any:
        return self.request("PATCH", path, role, **kw)


def seed_alerts(svc: Services) -> list[str]:
    alerts = [
        _alert(
            "PortScan", alert_id="a-0000001", dst_ip=WEB.ip, dst_host=WEB.hostname,
            dst_owner=WEB.owner_username, provenance={
                "row_id": 1, "flow_id": f"172.16.0.1-{WEB.ip}-4444-22-6", "true_label": "PortScan",
                "true_family": "PortScan"},
            context_text=f"ssh probe by {WEB.owner_name} from 172.16.0.1",
        ),
        _alert("DoS", alert_id="a-0000002", severity="High", dst_ip="192.168.10.8"),
        _alert("BruteForce", alert_id="a-0000003", severity="Critical", dst_ip="192.168.10.9"),
    ]  # fmt: skip
    with session_scope(svc.sessions) as s:
        for a in alerts:
            store_alert(s, a, svc.pseudonymiser, "seed")
    return [a.alert_id for a in alerts]


@pytest.fixture
def make_api() -> Iterator[Callable[..., Api]]:
    clients: list[TestClient] = []

    def factory(**settings_kw: Any) -> Api:
        s = make_settings(**settings_kw)
        engine = make_engine(s.database_url)
        create_all(engine)
        svc = build_services(s, engine=engine)
        svc.inventory_factory = lambda: INVENTORY
        svc.detection_factory = lambda _svc: FakeDetection()
        holder: dict[str, LLMClient | None] = {"llm": FakeLLM()}
        svc.explainer_factory = lambda sv: Explainer(
            make_kb(), holder["llm"], tokens=sv.pseudonymiser
        )
        with session_scope(svc.sessions) as session:
            for role in ROLES:
                session.add(User(username=role, hashed_password=hash_password(PASSWORD), role=role))
        seed_alerts(svc)
        client = TestClient(create_app(s, svc))
        clients.append(client)
        return Api(client, svc, holder)

    yield factory
    for c in clients:
        c.close()


@pytest.fixture
def api(make_api: Callable[..., Api]) -> Api:
    return make_api()


def flow(dst: str = "192.168.10.50", duration: float = 12.0, **kw: Any) -> dict[str, Any]:
    return {
        "Source IP": "172.16.0.1",
        "Destination IP": dst,
        "Destination Port": 22,
        "Flow Duration": duration,
        "Flow ID": f"172.16.0.1-{dst}-5555-22-6",
        **kw,
    }
