"""Admin only: users, the audit log, system metrics.

Admins manage accounts and read the audit trail but get only the manager view of alerts and
cannot reveal identities (separation of duties: the person who can grant access is not the
person who reads identities).
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alert_explainer.api import audit
from alert_explainer.api.auth import hash_password
from alert_explainer.api.deps import CurrentUser, admin_only, get_services, get_session
from alert_explainer.api.models import AlertRecord, AuditLog, ExplanationRow, User
from alert_explainer.api.schemas import (
    AuditEntry,
    AuditPage,
    ChainStatus,
    UserCreate,
    UserOut,
    UserUpdate,
)
from alert_explainer.api.services import Services

router = APIRouter(tags=["admin"])


def _user_out(u: User) -> UserOut:
    return UserOut(username=u.username, role=u.role, disabled=u.disabled)  # type: ignore[arg-type]


@router.get("/users", response_model=list[UserOut])
def list_users(
    admin: CurrentUser = Depends(admin_only), session: Session = Depends(get_session)
) -> list[UserOut]:
    return [_user_out(u) for u in session.scalars(select(User).order_by(User.username))]


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(
    body: UserCreate,
    admin: CurrentUser = Depends(admin_only),
    session: Session = Depends(get_session),
) -> UserOut:
    if session.scalar(select(User).where(User.username == body.username)) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Username already exists")
    user = User(
        username=body.username, hashed_password=hash_password(body.password), role=body.role
    )
    session.add(user)
    audit.record(
        session, "user.create", admin.username, admin.role, body.username,
        detail={"role": body.role},
    )  # fmt: skip
    session.commit()
    return _user_out(user)


@router.patch("/users/{username}", response_model=UserOut)
def update_user(
    username: str,
    body: UserUpdate,
    admin: CurrentUser = Depends(admin_only),
    session: Session = Depends(get_session),
) -> UserOut:
    user = session.scalar(select(User).where(User.username == username))
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found")
    removes_admin = user.role == "admin" and (
        (body.role is not None and body.role != "admin") or body.disabled is True
    )
    if removes_admin:
        admins = session.scalar(
            select(func.count()).select_from(User).where(User.role == "admin", ~User.disabled)
        )
        if (admins or 0) <= 1:
            raise HTTPException(status.HTTP_409_CONFLICT, "Cannot remove the last active admin")
    changes: dict[str, Any] = {}
    if body.role is not None and body.role != user.role:
        changes["role"] = [user.role, body.role]
        user.role = body.role
    if body.disabled is not None and body.disabled != user.disabled:
        changes["disabled"] = body.disabled
        user.disabled = body.disabled
    if body.password is not None:
        user.hashed_password = hash_password(body.password)
        changes["password"] = "changed"  # noqa: S105 - recorded as an event, never the value
    audit.record(session, "user.update", admin.username, admin.role, username, detail=changes)
    session.commit()
    return _user_out(user)


@router.get("/audit", response_model=AuditPage)
def read_audit(
    from_: str | None = Query(default=None, alias="from", description="ISO 8601 start"),
    to: str | None = Query(default=None, description="ISO 8601 end"),
    action: str | None = Query(default=None, max_length=48, pattern=r"^[a-z_.]+$"),
    username: str | None = Query(default=None, max_length=64),
    page: int = Query(default=1, ge=1, le=100_000),
    page_size: int = Query(default=50, ge=1, le=500),
    admin: CurrentUser = Depends(admin_only),
    session: Session = Depends(get_session),
) -> AuditPage:
    try:
        start, end = audit.parse_time(from_), audit.parse_time(to)
    except ValueError:
        raise HTTPException(422, "from/to must be ISO 8601") from None
    q = select(AuditLog)
    if start:
        q = q.where(AuditLog.ts >= start)
    if end:
        q = q.where(AuditLog.ts <= end)
    if action:
        q = q.where(AuditLog.action == action)
    if username:
        q = q.where(AuditLog.username == username)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(
        q.order_by(AuditLog.id.desc()).offset((page - 1) * page_size).limit(page_size)
    ).all()
    items = [AuditEntry(**audit.as_dict(r)) for r in rows]
    audit.record(
        session, "audit.read", admin.username, admin.role,
        detail={"from": from_, "to": to, "action": action, "returned": len(items)},
    )  # fmt: skip
    session.commit()
    return AuditPage(items=items, page=page, page_size=page_size, total=total)


@router.get("/audit/verify", response_model=ChainStatus)
def verify_audit(
    admin: CurrentUser = Depends(admin_only), session: Session = Depends(get_session)
) -> ChainStatus:
    check = audit.verify_chain(session)
    return ChainStatus(**check.__dict__)


@router.get("/metrics")
def metrics(
    admin: CurrentUser = Depends(admin_only),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    def grouped(column: Any) -> dict[str, int]:
        return {str(k): int(n) for k, n in session.execute(
            select(column, func.count()).group_by(column)
        ).all()}  # fmt: skip

    expl = session.execute(
        select(
            ExplanationRow.source,
            ExplanationRow.validator_passed,
            ExplanationRow.first_attempt_failures,
            ExplanationRow.latency_s,
        )
    ).all()
    latencies = [float(e.latency_s) for e in expl if e.source == "llm"]
    first_failures: Counter[str] = Counter()
    for e in expl:
        first_failures.update(e.first_attempt_failures or [])
    return {
        "alerts": {
            "total": session.scalar(select(func.count()).select_from(AlertRecord)) or 0,
            "by_severity": grouped(AlertRecord.severity),
            "by_family": grouped(AlertRecord.family),
        },
        "explanations": {
            "total": len(expl),
            "by_source": dict(Counter(e.source for e in expl)),
            "shown_validator_pass_rate": round(sum(e.validator_passed for e in expl) / len(expl), 4)
            if expl
            else None,
            "first_attempt_failures": dict(first_failures),
            "llm_latency_s_median": round(statistics.median(latencies), 2) if latencies else None,
        },
        "vault_entries": svc.vault.count(),
        "users_by_role": grouped(User.role),
        "audit_entries": session.scalar(select(func.count()).select_from(AuditLog)) or 0,
    }
