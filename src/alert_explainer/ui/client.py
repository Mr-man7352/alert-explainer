"""A small typed client for the Alert Explainer API, used by the dashboard (Day 13).

The dashboard never touches the database, the vault or the model: everything goes through the
API, so the same role checks, rate limits and audit entries apply to a click as to a ``curl``.
The bearer token lives only in the Streamlit session (server side), never in a URL or the browser.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"
TIMEOUT = httpx.Timeout(15.0)
EXPLAIN_TIMEOUT = httpx.Timeout(330.0)  # two LLM attempts at up to ~2.5 min each, then template


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail

    @property
    def unauthorised(self) -> bool:
        return self.status == 401


def api_url() -> str:
    url = os.environ.get("AE_API_URL", DEFAULT_URL).rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"AE_API_URL must be an http(s) URL, got {url!r}")
    return url


def make_http(base_url: str) -> httpx.Client:
    """The HTTP client (tests replace this with FastAPI's TestClient)."""
    return httpx.Client(base_url=base_url, timeout=TIMEOUT, follow_redirects=False)


def _detail(r: httpx.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        return r.reason_phrase or "error"
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(str(d.get("msg", d)) for d in detail)[:300]
    return str(detail or r.reason_phrase)[:300]


class ApiClient:
    def __init__(self, http: httpx.Client, token: str | None = None) -> None:
        self.http = http
        self.token = token

    @classmethod
    def from_env(cls, token: str | None = None) -> ApiClient:
        return cls(make_http(api_url()), token)

    def _call(self, method: str, path: str, **kw: Any) -> Any:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = self.http.request(method, path, headers=headers, **kw)
        except httpx.TimeoutException as e:
            raise ApiError(504, "The API did not answer in time") from e
        except httpx.TransportError as e:
            raise ApiError(503, "Cannot reach the API") from e
        if r.status_code >= 400:
            raise ApiError(r.status_code, _detail(r))
        return r.json()

    # --- auth
    def login(self, username: str, password: str) -> dict[str, Any]:
        data = self._call("POST", "/auth/token", data={"username": username, "password": password})
        self.token = data["access_token"]
        return data

    def me(self) -> dict[str, Any]:
        return self._call("GET", "/users/me")

    def health(self) -> bool:
        try:
            return self._call("GET", "/health").get("status") == "ok"
        except ApiError:
            return False

    # --- alerts
    def alerts(
        self,
        severity: str | None = None,
        family: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if severity:
            params["severity"] = severity
        if family:
            params["family"] = family
        return self._call("GET", "/alerts", params=params)

    def alert(self, alert_id: str, reveal: bool = False) -> dict[str, Any]:
        params = {"reveal": "true"} if reveal else None
        return self._call("GET", f"/alerts/{alert_id}", params=params)

    def explain(self, alert_id: str, audience: str = "analyst") -> dict[str, Any]:
        return self._call(
            "POST",
            f"/alerts/{alert_id}/explain",
            params={"audience": audience},
            timeout=EXPLAIN_TIMEOUT,
        )

    # --- admin
    def audit(
        self,
        page: int = 1,
        page_size: int = 50,
        action: str | None = None,
        username: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if action:
            params["action"] = action
        if username:
            params["username"] = username
        return self._call("GET", "/audit", params=params)

    def audit_verify(self) -> dict[str, Any]:
        return self._call("GET", "/audit/verify")

    def metrics(self) -> dict[str, Any]:
        return self._call("GET", "/metrics")
