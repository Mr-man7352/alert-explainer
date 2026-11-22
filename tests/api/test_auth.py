"""Day 11: login, JWT verification, and the transport-level controls."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from sqlalchemy import select

from alert_explainer.api.auth import AuthConfigError, TokenConfig, create_access_token
from alert_explainer.api.models import AuditLog, User
from alert_explainer.api.services import build_services
from alert_explainer.db import session_scope
from tests.api.conftest import PASSWORD, Api, make_settings


def _cfg(api: Api) -> TokenConfig:
    return api.services.token_config


def test_login_returns_a_short_lived_jwt(api: Api) -> None:
    r = api.client.post("/auth/token", data={"username": "analyst", "password": PASSWORD})
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer" and body["role"] == "analyst"
    assert body["expires_in"] == 20 * 60
    claims = jwt.decode(
        body["access_token"], _cfg(api).secret, algorithms=["HS256"],
        audience=_cfg(api).audience, issuer=_cfg(api).issuer,
    )  # fmt: skip
    assert {"sub", "role", "iss", "aud", "iat", "nbf", "exp", "jti"} <= set(claims)
    assert api.get("/users/me", "analyst").json() == {
        "username": "analyst", "role": "analyst", "disabled": False,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("username", "password"), [("analyst", "wrong password!!"), ("nobody", PASSWORD), ("", "x")]
)
def test_failed_logins_look_identical_and_are_audited(
    api: Api, username: str, password: str
) -> None:
    r = api.client.post("/auth/token", data={"username": username, "password": password})
    assert r.status_code in (401, 422)
    if r.status_code == 401:
        assert r.json() == {"detail": "Incorrect username or password"}
        with session_scope(api.services.sessions) as s:
            assert (
                s.scalar(select(AuditLog.action).order_by(AuditLog.id.desc()))
                == "auth.login_failed"
            )


def test_disabled_user_cannot_log_in_and_old_tokens_die(api: Api) -> None:
    token = api.token("viewer")
    with session_scope(api.services.sessions) as s:
        s.scalar(select(User).where(User.username == "viewer")).disabled = True  # type: ignore[union-attr]
    assert (
        api.client.get("/users/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    )
    r = api.client.post("/auth/token", data={"username": "viewer", "password": PASSWORD})
    assert r.status_code == 401 and r.json()["detail"] == "Incorrect username or password"


def test_role_change_invalidates_existing_tokens(api: Api) -> None:
    token = api.token("analyst")
    with session_scope(api.services.sessions) as s:
        s.scalar(select(User).where(User.username == "analyst")).role = "viewer"  # type: ignore[union-attr]
    r = api.client.get(
        "/alerts/a-0000001?reveal=true", headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 401


def _forge(api: Api, **override: object) -> str:
    cfg = _cfg(api)
    now = datetime.now(UTC)
    claims: dict[str, object] = {
        "sub": "admin", "role": "admin", "iss": cfg.issuer, "aud": cfg.audience,
        "iat": now, "nbf": now, "exp": now + timedelta(minutes=5), "jti": "x",
    }  # fmt: skip
    secret = str(override.pop("_secret", cfg.secret))
    alg = str(override.pop("_alg", "HS256"))
    claims.update(override)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, secret, algorithm=alg)


@pytest.mark.parametrize(
    "override",
    [
        {"_secret": "another-secret-" + "y" * 40},  # wrong key
        {"exp": datetime.now(UTC) - timedelta(minutes=10)},  # expired
        {"aud": "someone-else"},
        {"iss": "evil"},
        {"jti": None},  # a required claim missing
        {"role": "analyst"},  # role in token differs from the database
        {"sub": "ghost"},  # no such user
        {"_alg": "HS512"},  # only HS256 is accepted
    ],
)
def test_forged_or_stale_tokens_are_rejected(api: Api, override: dict) -> None:
    token = _forge(api, **override)
    r = api.client.get("/audit", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_alg_none_is_rejected(api: Api) -> None:
    cfg = _cfg(api)
    now = int(datetime.now(UTC).timestamp())
    token = jwt.encode(
        {"sub": "admin", "role": "admin", "iss": cfg.issuer, "aud": cfg.audience, "iat": now,
         "nbf": now, "exp": now + 300, "jti": "x"}, key=None, algorithm="none",
    )  # fmt: skip
    assert api.client.get("/audit", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_a_valid_forged_token_works_only_with_the_real_secret(api: Api) -> None:
    good = _forge(api)
    assert api.client.get("/audit", headers={"Authorization": f"Bearer {good}"}).status_code == 200
    token, _ = create_access_token(_cfg(api), "admin", "admin")
    assert api.client.get("/audit", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_login_is_rate_limited(make_api) -> None:  # type: ignore[no-untyped-def]
    api = make_api(rate_limit_login="3/minute")
    codes = [
        api.client.post("/auth/token", data={"username": "x", "password": "y" * 12}).status_code
        for _ in range(5)
    ]
    assert codes == [401, 401, 401, 429, 429]


@pytest.mark.parametrize("secret", ["", "replace-with-32-byte-random-string", "short"])
def test_startup_refuses_weak_jwt_secret(secret: str) -> None:
    with pytest.raises(AuthConfigError):
        build_services(make_settings(jwt_secret=secret))


def test_security_headers_cors_and_body_limit(api: Api) -> None:
    r = api.client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    for header in ("x-content-type-options", "x-frame-options", "content-security-policy"):
        assert header in r.headers
    assert r.headers["cache-control"] == "no-store"
    ok = api.client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    evil = api.client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers
    big = api.post("/detect", "analyst", content=b"{" + b" " * 300_000 + b"}",
                   headers={"Content-Type": "application/json"})  # fmt: skip
    assert big.status_code == 413


def test_docs_can_be_switched_off(make_api) -> None:  # type: ignore[no-untyped-def]
    assert make_api().client.get("/openapi.json").status_code == 200
    assert make_api(api_docs=False).client.get("/openapi.json").status_code == 404
