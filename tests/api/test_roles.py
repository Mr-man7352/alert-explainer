"""Day 11 "done when": role tests pass for every endpoint.

``PERMISSIONS`` lists every route with the roles allowed to use it. Each route is called by
an anonymous client and by each role: allowed roles must not get 401/403; everyone else must get
401 (no token) or 403 (wrong role). ``test_every_route_is_in_the_table`` fails if a route is
added to the app without being added here, so nothing ships untested.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.routing import APIRoute

from tests.api.conftest import ROLES, Api, flow

PUBLIC = "public"
PERMISSIONS: dict[tuple[str, str], tuple[str, ...]] = {
    ("GET", "/health"): (PUBLIC,),
    ("POST", "/auth/token"): (PUBLIC,),
    ("GET", "/users/me"): ROLES,
    ("GET", "/alerts"): ROLES,
    ("GET", "/alerts/{alert_id}"): ROLES,
    ("POST", "/alerts/{alert_id}/explain"): ("analyst",),
    ("POST", "/detect"): ("analyst",),
    ("POST", "/detect/parquet"): ("analyst",),
    ("GET", "/users"): ("admin",),
    ("POST", "/users"): ("admin",),
    ("PATCH", "/users/{username}"): ("admin",),
    ("GET", "/audit"): ("admin",),
    ("GET", "/audit/verify"): ("admin",),
    ("GET", "/metrics"): ("admin",),
}
DOCS = {("GET", "/openapi.json"), ("GET", "/docs"), ("GET", "/docs/oauth2-redirect")}


def api_routes(routes: list[Any]) -> list[APIRoute]:
    """Every APIRoute, also inside included routers (newer FastAPI wraps them; no prefixes here)."""
    out: list[APIRoute] = []
    for r in routes:
        if isinstance(r, APIRoute):
            out.append(r)
        elif hasattr(r, "original_router"):
            out.extend(api_routes(r.original_router.routes))
    return out


def _parquet() -> bytes:
    import io

    import polars as pl

    buf = io.BytesIO()
    pl.DataFrame([flow()]).write_parquet(buf)
    return buf.getvalue()


def _call(api: Api, method: str, path: str, role: str | None) -> Any:
    real = path.replace("{alert_id}", "a-0000001").replace("{username}", "viewer")
    kw: dict[str, Any] = {}
    if path == "/auth/token":
        kw["data"] = {"username": "viewer", "password": "correct horse battery staple"}
    elif path == "/detect":
        kw["json"] = {"flows": [flow()]}
    elif path == "/detect/parquet":
        kw["files"] = {"file": ("flows.parquet", _parquet(), "application/octet-stream")}
    elif path == "/users" and method == "POST":
        kw["json"] = {"username": f"new_{role}", "password": "a-long-password-1", "role": "viewer"}
    elif method == "PATCH":
        kw["json"] = {"disabled": False}
    return api.request(method, real, role, **kw)


def test_every_route_is_in_the_table(api: Api) -> None:
    routes = {
        (m, r.path)
        for r in api_routes(api.client.app.routes)  # type: ignore[attr-defined]
        for m in r.methods
    }
    routes -= DOCS
    assert routes == set(PERMISSIONS), routes ^ set(PERMISSIONS)


def test_role_dependencies_match_the_table(api: Api) -> None:
    """The route's own dependency declares the same roles as the table (no drift)."""
    for r in api_routes(api.client.app.routes):  # type: ignore[attr-defined]
        for m in r.methods:
            allowed = PERMISSIONS[(m, r.path)]
            declared = {
                role
                for d in r.dependant.dependencies
                for role in getattr(d.call, "allowed_roles", ())
            }
            if allowed == (PUBLIC,) or r.path == "/users/me":
                assert not declared
            else:
                assert declared == set(allowed), (m, r.path)


@pytest.mark.parametrize(("method", "path"), sorted(PERMISSIONS))
@pytest.mark.parametrize("role", [None, *ROLES])
def test_role_matrix(api: Api, method: str, path: str, role: str | None) -> None:
    allowed = PERMISSIONS[(method, path)]
    r = _call(api, method, path, role)
    if PUBLIC in allowed or (role is not None and role in allowed):
        assert r.status_code not in (401, 403), (method, path, role, r.status_code, r.text)
        assert r.status_code < 500, r.text
    elif role is None:
        assert r.status_code == 401, (method, path, r.status_code)
    else:
        assert r.status_code == 403, (method, path, role, r.status_code)
        assert r.json() == {"detail": "Not permitted for your role"}


@pytest.mark.parametrize("role", ["viewer", "admin"])
def test_only_analysts_can_reveal(api: Api, role: str) -> None:
    assert api.get("/alerts/a-0000001?reveal=true", role).status_code == 403
    assert api.get("/alerts/a-0000001?reveal=true", "analyst").status_code == 200


def test_denials_are_audited(api: Api) -> None:
    api.get("/audit", "viewer")
    api.get("/alerts/a-0000001?reveal=true", "viewer")
    entries = api.get("/audit?action=authz.denied", "admin").json()["items"]
    paths = {e["detail"]["path"] for e in entries}
    assert {"/audit", "/alerts/a-0000001"} <= paths
    assert all(e["username"] == "viewer" for e in entries)
