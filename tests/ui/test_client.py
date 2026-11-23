"""Day 13: the dashboard's API client against the real app (SQLite, fake LLM)."""

from __future__ import annotations

import httpx
import pytest

from alert_explainer.ui.client import ApiClient, ApiError, api_url
from tests.api.conftest import PASSWORD, Api


def _client(api: Api, role: str | None = None) -> ApiClient:
    c = ApiClient(api.client)
    if role:
        c.login(role, PASSWORD)
    return c


def test_login_and_me(api: Api) -> None:
    c = _client(api)
    data = c.login("analyst", PASSWORD)
    assert data["role"] == "analyst" and c.token
    assert c.me()["username"] == "analyst" and c.health()


def test_bad_login_is_a_401(api: Api) -> None:
    with pytest.raises(ApiError) as e:
        _client(api).login("analyst", "wrong password!!")
    assert e.value.unauthorised and "Incorrect" in e.value.detail


def test_alerts_filters_and_detail_by_role(api: Api) -> None:
    viewer, analyst = _client(api, "viewer"), _client(api, "analyst")
    page = viewer.alerts(severity="High")
    assert page["total"] == 1 and page["items"][0]["family"] == "DoS"
    analyst.explain("a-0000001")
    v, a = viewer.alert("a-0000001"), analyst.alert("a-0000001")
    assert v["view"] == "manager" and v["manager"] and v["analyst"] is None
    assert a["view"] == "analyst" and a["analyst"] and a["alert_data"]


def test_reveal_is_analyst_only(api: Api) -> None:
    r = _client(api, "analyst").alert("a-0000001", reveal=True)
    assert r["revealed"] and r["revealed_tokens"]
    with pytest.raises(ApiError) as e:
        _client(api, "viewer").alert("a-0000001", reveal=True)
    assert e.value.status == 403


def test_admin_endpoints(api: Api) -> None:
    admin = _client(api, "admin")
    assert admin.audit(action="auth.login")["total"] >= 1
    assert admin.audit_verify()["ok"]
    assert admin.metrics()["alerts"]["total"] == 3
    with pytest.raises(ApiError) as e:
        _client(api, "viewer").metrics()
    assert e.value.status == 403


def test_unreachable_api_is_a_503() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    c = ApiClient(httpx.Client(base_url="http://api", transport=httpx.MockTransport(refuse)))
    with pytest.raises(ApiError) as e:
        c.alerts()
    assert e.value.status == 503 and not c.health()


def test_api_url_must_be_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AE_API_URL", "file:///etc/passwd")
    with pytest.raises(ValueError):
        api_url()
    monkeypatch.setenv("AE_API_URL", "http://api:8000/")
    assert api_url() == "http://api:8000"
