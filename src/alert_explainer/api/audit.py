"""Audit log (blueprint §9): who did what, when, to which resource; append-only, hash-chained.

What is recorded: logins (success and failure), detect runs, alert list and reads, every
**reveal** (with the tokens revealed, never the values), every explanation (prompt hash, model,
validator result), user management and audit reads. The detail never contains identifiers:
resource ids and tokens only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from alert_explainer.api.models import AuditLog
from alert_explainer.db import utcnow

GENESIS = "0" * 64
CHAIN_LOCK_ID = 4_210_017  # pg_advisory_xact_lock key: one writer extends the chain at a time


def _canonical(row: AuditLog) -> bytes:
    body = {
        "ts": row.ts.isoformat(timespec="microseconds"),
        "username": row.username,
        "role": row.role,
        "action": row.action,
        "resource_id": row.resource_id,
        "detail": row.detail or {},
        "prompt_hash": row.prompt_hash,
        "model_version": row.model_version,
        "validator_result": row.validator_result,
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def row_hash(prev_hash: str, row: AuditLog) -> str:
    return hashlib.sha256(prev_hash.encode() + b"|" + _canonical(row)).hexdigest()


def record(
    session: Session,
    action: str,
    username: str | None = None,
    role: str | None = None,
    resource_id: str | None = None,
    detail: dict[str, Any] | None = None,
    prompt_hash: str | None = None,
    model_version: str | None = None,
    validator_result: str | None = None,
) -> AuditLog:
    """Append one entry in the caller's transaction (committed with the action it records)."""
    if session.get_bind().dialect.name == "postgresql":
        session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": CHAIN_LOCK_ID})
    prev = session.scalar(select(AuditLog.row_hash).order_by(AuditLog.id.desc()).limit(1))
    row = AuditLog(
        ts=utcnow(),
        username=username,
        role=role,
        action=action,
        resource_id=resource_id,
        detail=detail or {},
        prompt_hash=prompt_hash,
        model_version=model_version,
        validator_result=validator_result,
        prev_hash=prev or GENESIS,
    )
    row.row_hash = row_hash(row.prev_hash, row)
    session.add(row)
    session.flush()
    return row


@dataclass(frozen=True)
class ChainCheck:
    ok: bool
    entries: int
    first_bad_id: int | None = None
    reason: str | None = None


def verify_chain(session: Session) -> ChainCheck:
    prev, n = GENESIS, 0
    for row in session.scalars(select(AuditLog).order_by(AuditLog.id)):
        n += 1
        if row.prev_hash != prev:
            return ChainCheck(False, n, row.id, "prev_hash does not match the previous row")
        if row_hash(prev, row) != row.row_hash:
            return ChainCheck(False, n, row.id, "row content does not match its hash")
        prev = row.row_hash
    return ChainCheck(True, n)


def as_dict(row: AuditLog) -> dict[str, Any]:
    return {
        "id": row.id,
        "ts": row.ts.isoformat(),
        "username": row.username,
        "role": row.role,
        "action": row.action,
        "resource_id": row.resource_id,
        "detail": row.detail,
        "prompt_hash": row.prompt_hash,
        "model_version": row.model_version,
        "validator_result": row.validator_result,
        "row_hash": row.row_hash,
    }


def parse_time(value: str | None) -> datetime | None:
    if value is None:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=utcnow().tzinfo)
