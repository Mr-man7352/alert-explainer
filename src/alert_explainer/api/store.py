"""Write alerts to the database, pseudonymised (used by ``POST /detect`` and ``ae load-alerts``)."""

from __future__ import annotations

import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alert_explainer.api.models import AlertRecord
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


def store_alert(
    session: Session, alert: Alert, pseudo: Pseudonymiser, created_by: str | None = None
) -> AlertRecord | None:
    """Insert one alert (pseudonymised). Returns None if the id already exists."""
    if session.get(AlertRecord, alert.alert_id) is not None:
        return None
    stored = pseudonymise_alert(alert, pseudo)
    rec = AlertRecord(
        alert_id=stored.alert_id,
        created_by=created_by,
        timestamp=stored.timestamp,
        family=stored.family,
        severity=stored.severity,
        confidence=stored.confidence,
        affected_token=affected_token(stored),
        data=stored.model_dump(mode="json"),
    )
    session.add(rec)
    return rec


def next_api_row_id(session: Session) -> int:
    # "a-<digits>": longer is larger, then lexical order is numeric order
    last = session.scalar(
        select(AlertRecord.alert_id)
        .order_by(func.length(AlertRecord.alert_id).desc(), AlertRecord.alert_id.desc())
        .limit(1)
    )
    m = re.match(r"^a-(\d+)$", last or "")
    return max(API_ID_START, int(m.group(1)) if m else 0) + 1
