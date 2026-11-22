"""Retention (blueprint §8, DPIA): ``uv run ae retention --days N``.

Deletes alerts (and, by cascade, their explanations) created more than N days ago, then shreds
the vault entries that were created before the cutoff and that no remaining alert or
explanation mentions. The audit log is kept: it holds no identifiers, and it is the record that
the deletion happened. Run it daily from cron or a scheduled container in a real deployment.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from alert_explainer.api import audit
from alert_explainer.api.models import AlertRecord, ExplanationRow
from alert_explainer.db import session_scope, utcnow
from alert_explainer.privacy.pseudonymise import TOKEN_RE
from alert_explainer.privacy.vault import Vault


def run_retention(
    sessions: sessionmaker[Session], vault: Vault, days: int, now: datetime | None = None
) -> dict[str, Any]:
    now = now or utcnow()
    cutoff = now - timedelta(days=days)
    with session_scope(sessions) as s:
        n_expl = s.execute(delete(ExplanationRow).where(ExplanationRow.created_at < cutoff))
        n_alerts = s.execute(delete(AlertRecord).where(AlertRecord.created_at < cutoff))
        deleted_expl = int(getattr(n_expl, "rowcount", 0) or 0)
        deleted_alerts = int(getattr(n_alerts, "rowcount", 0) or 0)
    keep: set[str] = set()
    with session_scope(sessions) as s:
        for data in s.scalars(select(AlertRecord.data)):
            keep.update(TOKEN_RE.findall(json.dumps(data)))
        for data in s.scalars(select(ExplanationRow.explanation)):
            keep.update(TOKEN_RE.findall(json.dumps(data)))
    shredded = vault.purge(timedelta(days=days), keep=keep, now=now)
    result = {
        "days": days,
        "cutoff": cutoff.isoformat(),
        "alerts_deleted": deleted_alerts,
        "explanations_deleted": deleted_expl,
        "vault_entries_shredded": shredded,
        "tokens_still_referenced": len(keep),
    }
    with session_scope(sessions) as s:
        audit.record(s, "retention.run", "system", "system", detail=result)
    return result
