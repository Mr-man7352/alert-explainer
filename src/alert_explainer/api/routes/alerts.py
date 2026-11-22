"""Alerts: list, read (view by role, analyst reveal), and (re)explain.

- ``GET /alerts`` (any role): paginated summaries, filter by severity and family.
- ``GET /alerts/{id}`` (any role): viewers and admins get the summary and the **manager view**;
  analysts also get the analyst view and the full pseudonymised alert. ``?reveal=true`` is for
  analysts only and replaces tokens with real values from the vault; every reveal is audited
  with the tokens revealed (never the values).
- ``POST /alerts/{id}/explain?audience=manager|analyst`` (analyst): generates a new explanation
  (both views come from one LLM call; ``audience`` picks which is returned). One LLM call runs at a
  time; a request that cannot get the slot within a few seconds gets 503 rather than queueing
  without limit (blueprint §14, denial of service).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alert_explainer.api import audit
from alert_explainer.api.deps import (
    CurrentUser,
    analyst_only,
    get_services,
    get_session,
    limit,
    limiter,
    viewer_or_above,
)
from alert_explainer.api.models import AlertRecord, ExplanationRow
from alert_explainer.api.schemas import (
    AlertDetail,
    AlertPage,
    AlertSummary,
    ExplanationMeta,
)
from alert_explainer.api.services import Services, ServiceUnavailable
from alert_explainer.explain.schemas import Alert, AnalystView, ManagerView
from alert_explainer.privacy.alerts import reveal
from alert_explainer.privacy.vault import VaultError

router = APIRouter(tags=["alerts"])
SEVERITIES = ("Low", "Medium", "High", "Critical")
HIDDEN_PROVENANCE = ("true_label", "true_family")  # evaluation only: never served


def summary(rec: AlertRecord, explained: bool) -> AlertSummary:
    return AlertSummary(
        alert_id=rec.alert_id,
        timestamp=rec.timestamp,
        family=rec.family,
        severity=rec.severity,
        confidence=rec.confidence,
        affected=rec.affected_token,
        dst_port=int(rec.data["dst_port"]),
        protocol=str(rec.data["protocol"]),
        explained=explained,
    )


def explanation_meta(row: ExplanationRow) -> ExplanationMeta:
    return ExplanationMeta(
        id=row.id,
        source=row.source,  # type: ignore[arg-type]
        created_at=row.created_at.isoformat(),
        validator_passed=row.validator_passed,
        first_attempt_failures=list(row.first_attempt_failures or []),
        attempts=row.attempts,
        model=row.model,
        prompt_version=row.prompt_version,
        prompt_hash=row.prompt_hash,
        latency_s=row.latency_s,
    )


def latest_explanation(session: Session, alert_id: str) -> ExplanationRow | None:
    return session.scalar(
        select(ExplanationRow)
        .where(ExplanationRow.alert_id == alert_id)
        .order_by(ExplanationRow.id.desc())
        .limit(1)
    )


def _alert_or_404(session: Session, alert_id: str) -> AlertRecord:
    rec = session.get(AlertRecord, alert_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Alert not found")
    return rec


def analyst_alert_data(rec: AlertRecord) -> dict[str, Any]:
    data = dict(rec.data)
    prov = {k: v for k, v in (data.get("provenance") or {}).items() if k not in HIDDEN_PROVENANCE}
    data["provenance"] = prov
    return data


@router.get("/alerts", response_model=AlertPage)
def list_alerts(
    severity: Literal["Low", "Medium", "High", "Critical"] | None = None,
    family: str | None = Query(default=None, max_length=32, pattern=r"^[A-Za-z0-9_\-]+$"),
    page: int = Query(default=1, ge=1, le=10_000),
    page_size: int = Query(default=20, ge=1, le=100),
    user: CurrentUser = Depends(viewer_or_above),
    session: Session = Depends(get_session),
) -> AlertPage:
    q = select(AlertRecord)
    if severity:
        q = q.where(AlertRecord.severity == severity)
    if family:
        q = q.where(AlertRecord.family == family)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(
        q.order_by(AlertRecord.created_at.desc(), AlertRecord.alert_id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    explained = set(
        session.scalars(
            select(ExplanationRow.alert_id).where(
                ExplanationRow.alert_id.in_([r.alert_id for r in rows])
            )
        )
    )
    audit.record(
        session,
        "alert.list",
        user.username,
        user.role,
        detail={"severity": severity, "family": family, "page": page, "returned": len(rows)},
    )
    session.commit()
    return AlertPage(
        items=[summary(r, r.alert_id in explained) for r in rows],
        page=page,
        page_size=page_size,
        total=total,
    )


@router.get("/alerts/{alert_id}", response_model=AlertDetail)
def get_alert(
    alert_id: str,
    reveal_ids: bool = Query(default=False, alias="reveal"),
    user: CurrentUser = Depends(viewer_or_above),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> AlertDetail:
    rec = _alert_or_404(session, alert_id)
    if reveal_ids and user.role != "analyst":
        audit.record(
            session, "authz.denied", user.username, user.role, alert_id,
            detail={"method": "GET", "path": f"/alerts/{alert_id}", "required": ["analyst"],
                    "reveal": True},
        )  # fmt: skip
        session.commit()
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only analysts can reveal identities")
    row = latest_explanation(session, alert_id)
    is_analyst = user.role == "analyst"
    detail = AlertDetail(
        view="analyst" if is_analyst else "manager",
        alert=summary(rec, row is not None),
        manager=ManagerView.model_validate(row.explanation["manager"]) if row else None,
        analyst=AnalystView.model_validate(row.explanation["analyst"])
        if row and is_analyst
        else None,
        alert_data=analyst_alert_data(rec) if is_analyst else None,
        explanation=explanation_meta(row) if row else None,
    )
    action = "alert.view"
    revealed: list[str] = []
    if reveal_ids:
        try:
            raw, revealed = reveal(detail.model_dump(mode="json"), svc.tokens)
        except VaultError as e:  # FERNET_KEY changed without `ae vault-rotate`
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Vault unavailable") from e
        detail = AlertDetail.model_validate({**raw, "revealed": True, "revealed_tokens": revealed})
        action = "alert.reveal"
    audit.record(
        session,
        action,
        user.username,
        user.role,
        alert_id,
        detail={"view": detail.view, "revealed_tokens": revealed} if reveal_ids else
        {"view": detail.view},
    )  # fmt: skip
    session.commit()
    return detail


@router.post("/alerts/{alert_id}/explain", response_model=AlertDetail)
@limiter.limit(limit("explain"))
def explain_alert(
    request: Request,
    alert_id: str,
    audience: Literal["manager", "analyst"] = "analyst",
    user: CurrentUser = Depends(analyst_only),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> AlertDetail:
    rec = _alert_or_404(session, alert_id)
    alert = Alert.model_validate(rec.data)
    if not svc.llm_slot.acquire(timeout=svc.settings.explain_wait_seconds):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The explainer is busy; try again shortly",
            headers={"Retry-After": "30"},
        )
    try:
        record = svc.explainer.explain(alert)
    except ServiceUnavailable as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    finally:
        svc.llm_slot.release()
    first = record.attempts[0].validation.checks_failed if record.attempts else []
    row = ExplanationRow(
        alert_id=alert_id,
        created_by=user.username,
        source=record.source,
        explanation=record.explanation.model_dump(mode="json"),
        validator_passed=record.shown_validation.passed,
        first_attempt_failures=first,
        attempts=len(record.attempts),
        model=record.llm.model if record.llm else None,
        model_digest=record.llm.digest if record.llm else None,
        prompt_version=record.prompt_version,
        prompt_hash=record.prompt_hash,
        latency_s=record.total_latency_s,
    )
    session.add(row)
    session.flush()
    audit.record(
        session,
        "alert.explain",
        user.username,
        user.role,
        alert_id,
        detail={
            "explanation_id": row.id,
            "source": record.source,
            "attempts": len(record.attempts),
            "first_attempt_failures": first,
            "audience": audience,
        },
        prompt_hash=record.prompt_hash,
        model_version=(
            f"{record.llm.model}@{(record.llm.digest or '')[:19]}" if record.llm else "template"
        ),
        validator_result="pass" if record.shown_validation.passed else "fail",
    )
    session.commit()
    return AlertDetail(
        view=audience,
        alert=summary(rec, True),
        manager=record.explanation.manager,
        analyst=record.explanation.analyst if audience == "analyst" else None,
        alert_data=analyst_alert_data(rec) if audience == "analyst" else None,
        explanation=explanation_meta(row),
    )
