"""``POST /auth/token`` (OAuth2 password flow → JWT) and ``GET /users/me``."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from alert_explainer.api import audit
from alert_explainer.api.auth import create_access_token, verify_password
from alert_explainer.api.deps import (
    CurrentUser,
    get_current_user,
    get_services,
    get_session,
    limit,
    limiter,
)
from alert_explainer.api.models import User
from alert_explainer.api.schemas import TokenResponse, UserOut
from alert_explainer.api.services import Services

router = APIRouter(tags=["auth"])
LOGIN_FAILED = "Incorrect username or password"


@router.post("/auth/token", response_model=TokenResponse)
@limiter.limit(limit("login"))
def login(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends(),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> TokenResponse:
    username = form.username.strip().lower()[:64]
    user = session.scalar(select(User).where(User.username == username))
    ok = verify_password(form.password, user.hashed_password if user else None)
    if user is None or not ok or user.disabled:
        audit.record(
            session,
            "auth.login_failed",
            username,
            detail={"reason": "disabled" if (user and ok) else "bad_credentials"},
        )
        session.commit()
        # Same message for unknown user, wrong password and disabled account.
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, LOGIN_FAILED, headers={"WWW-Authenticate": "Bearer"}
        )
    token, expires_in = create_access_token(svc.token_config, user.username, user.role)
    audit.record(session, "auth.login", user.username, user.role)
    session.commit()
    return TokenResponse(access_token=token, expires_in=expires_in, role=user.role)  # type: ignore[arg-type]


@router.get("/users/me", response_model=UserOut)
def me(user: CurrentUser = Depends(get_current_user)) -> UserOut:
    return UserOut(username=user.username, role=user.role, disabled=False)  # type: ignore[arg-type]
