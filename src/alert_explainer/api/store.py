"""Write alerts (pseudonymised) and explanations to the database.

Used by ``POST /detect``, ``POST /alerts/{id}/explain``, ``ae load-alerts`` and ``ae seed-demo``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alert_explainer.api import audit
from alert_explainer.api.models import AlertRecord, ExplanationRow
from alert_explainer.explain.explainer import ExplanationRecord
from alert_explainer.explain.schemas import Alert
from alert_explainer.privacy.alerts import pseudonymise_alert
from alert_explainer.privacy.pseudonymise import Pseudonymiser

API_ID_START = 10_000_000  # ids for alerts created through the API: above every CIC-IDS2017 row


def affected_token(alert: Alert) -> str | None:
    if alert.affected_asset == "dst":
        return alert.dst_host or alert.dst_ip
    if alert.affected_asset == "src":
        return alert.src_host or alert.src_ip
    return None


def _record(stored: Alert, created_by: str | None) -> AlertRecord:
    return AlertRecord(
        alert_id=stored.alert_id,
        created_by=created_by,
        timestamp=stored.timestamp,
        family=stored.family,
        severity=stored.severity,
        confidence=stored.confidence,
        affected_token=affected_token(stored),
        data=stored.model_dump(mode="json"),
    )


def store_alerts(
    session: Session,
    alerts: Sequence[Alert],
    pseudo: Pseudonymiser,
    created_by: str | None = None,
) -> list[AlertRecord]:
    """Insert the alerts whose ids are new (pseudonymised); returns the new records.

    Every alert is pseudonymised **before** this session writes anything. The vault commits new
    tokens in its own transaction, and on SQLite a pending write in the caller's transaction
    holds the database lock, so pseudonymising between inserts deadlocks within one process
    ("database is locked"; found on Day 13: ``ae load-alerts`` and ``POST /detect`` with two or
    more alerts failed on a file database, PostgreSQL was unaffected). Call it before anything
    else in the transaction writes.
    """
    ids = [a.alert_id for a in alerts]
    with session.no_autoflush:
        existing = set(
            session.scalars(select(AlertRecord.alert_id).where(AlertRecord.alert_id.in_(ids)))
        )
    new: dict[str, Alert] = {}
    for a in alerts:
        if a.alert_id not in existing:
            new.setdefault(a.alert_id, a)
    stored = [pseudonymise_alert(a, pseudo) for a in new.values()]
    records = [_record(a, created_by) for a in stored]
    session.add_all(records)
    return records


def store_alert(
    session: Session, alert: Alert, pseudo: Pseudonymiser, created_by: str | None = None
) -> AlertRecord | None:
    """Insert one alert (pseudonymised). Returns None if the id already exists."""
    records = store_alerts(session, [alert], pseudo, created_by)
    return records[0] if records else None


def next_api_row_id(session: Session) -> int:
    # "a-<digits>": longer is larger, then lexical order is numeric order
    last = session.scalar(
        select(AlertRecord.alert_id)
        .order_by(func.length(AlertRecord.alert_id).desc(), AlertRecord.alert_id.desc())
        .limit(1)
    )
    m = re.match(r"^a-(\d+)$", last or "")
    return max(API_ID_START, int(m.group(1)) if m else 0) + 1


def store_explanation(
    session: Session,
    alert_id: str,
    record: ExplanationRecord,
    username: str,
    role: str,
    audience: str = "analyst",
) -> ExplanationRow:
    """Insert one explanation and its audit entry in the caller's transaction."""
    first = record.attempts[0].validation.checks_failed if record.attempts else []
    row = ExplanationRow(
        alert_id=alert_id,
        created_by=username,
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
        username,
        role,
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
    return row
