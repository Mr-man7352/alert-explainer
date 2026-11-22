"""FastAPI dependencies: database session, current user, role checks, rate limiter.

Role checks are dependencies (``require_role("analyst")``) attached to every route that needs
one; ``tests/api/test_roles.py`` checks every route in the app against a permission table, so a
new route without a role check fails CI. A denied request is itself audit-logged
(``authz.denied``): repeated privilege probing shows up in the log.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import select
from sqlalchemy.orm import Session

from alert_explainer.api import audit
from alert_explainer.api.auth import decode_access_token
from alert_explainer.api.models import User
from alert_explainer.api.services import Services
from alert_explainer.db import session_scope

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token", auto_error=False)

# One limiter for the process; limits are read from the app's settings on every request
# (``LIMITS`` is filled by ``create_app``), so tests can lower them.
LIMITS: dict[str, str] = {"login": "5/minute", "explain": "10/minute", "detect": "30/minute"}
limiter = Limiter(key_func=get_remote_address, headers_enabled=False)


def limit(name: str) -> Callable[[], str]:
    return lambda: LIMITS[name]


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_session(svc: Services = Depends(get_services)) -> Iterator[Session]:
    """A session per request. Handlers commit explicitly; anything uncommitted is rolled back."""
    session = svc.sessions()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@dataclass(frozen=True)
class CurrentUser:
    username: str
    role: str


def _unauthorised(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def get_current_user(
    token: str | None = Depends(oauth2_scheme),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> CurrentUser:
    if not token:
        raise _unauthorised()
    try:
        claims = decode_access_token(svc.token_config, token)
    except jwt.InvalidTokenError:
        raise _unauthorised("Invalid or expired token") from None
    user = session.scalar(select(User).where(User.username == claims.sub))
    # The database is the authority: a disabled or re-roled user's old tokens stop working.
    if user is None or user.disabled or user.role != claims.role:
        raise _unauthorised("Invalid or expired token")
    return CurrentUser(user.username, user.role)


def require_role(*roles: str) -> Callable[..., CurrentUser]:
    allowed = frozenset(roles)

    def check(
        request: Request,
        user: CurrentUser = Depends(get_current_user),
        svc: Services = Depends(get_services),
    ) -> CurrentUser:
        if user.role not in allowed:
            with session_scope(svc.sessions) as s:
                audit.record(
                    s,
                    "authz.denied",
                    user.username,
                    user.role,
                    detail={
                        "method": request.method,
                        "path": request.url.path,
                        "required": sorted(allowed),
                    },
                )
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Not permitted for your role")
        return user

    check.allowed_roles = allowed  # type: ignore[attr-defined]  # read by the role tests
    return check


ANY_ROLE = ("viewer", "analyst", "admin")
viewer_or_above = require_role(*ANY_ROLE)
analyst_only = require_role("analyst")
admin_only = require_role("admin")
