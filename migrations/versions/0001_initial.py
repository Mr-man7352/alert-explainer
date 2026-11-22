"""Initial schema: users, alerts, explanations, pseudonym_vault, audit_log (Days 10–11).

Also makes ``audit_log`` append-only (triggers on SQLite and PostgreSQL) and, on PostgreSQL, gives
the application role (``APP_DB_USER``, default ``ae_app``, created by
``docker/postgres/init-app-role.sh``) INSERT and SELECT only on ``audit_log``.

Revision ID: 0001
Revises:
Create Date: 2026-11-22
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from alert_explainer.api.models import append_only_statements

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TS = sa.DateTime(timezone=True)


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("disabled", sa.Boolean, nullable=False),
        sa.Column("created_at", TS, nullable=False),
        sa.CheckConstraint("role IN ('viewer', 'analyst', 'admin')", name="ck_users_role"),
    )
    op.create_index("ix_users_username", "users", ["username"], unique=True)

    op.create_table(
        "alerts",
        sa.Column("alert_id", sa.String(32), primary_key=True),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("created_by", sa.String(64)),
        sa.Column("timestamp", sa.String(32)),
        sa.Column("family", sa.String(32), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("affected_token", sa.String(24)),
        sa.Column("data", _json(), nullable=False),
    )
    op.create_index("ix_alerts_created_at", "alerts", ["created_at"])
    op.create_index("ix_alerts_family", "alerts", ["family"])
    op.create_index("ix_alerts_severity", "alerts", ["severity"])

    op.create_table(
        "explanations",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column(
            "alert_id",
            sa.String(32),
            sa.ForeignKey("alerts.alert_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("created_by", sa.String(64)),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("explanation", _json(), nullable=False),
        sa.Column("validator_passed", sa.Boolean, nullable=False),
        sa.Column("first_attempt_failures", _json(), nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("model", sa.String(128)),
        sa.Column("model_digest", sa.String(128)),
        sa.Column("prompt_version", sa.String(32), nullable=False),
        sa.Column("prompt_hash", sa.String(64), nullable=False),
        sa.Column("latency_s", sa.Float, nullable=False),
    )
    op.create_index("ix_explanations_alert_id", "explanations", ["alert_id"])
    op.create_index("ix_explanations_created_at", "explanations", ["created_at"])

    op.create_table(
        "pseudonym_vault",
        sa.Column("token", sa.String(24), primary_key=True),
        sa.Column("entity_type", sa.String(16), nullable=False),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("value_encrypted", sa.LargeBinary, nullable=True),
        sa.Column("value_index", sa.String(64), nullable=True),
        sa.Column("created_at", TS, nullable=False),
        sa.UniqueConstraint("entity_type", "seq", name="uq_vault_entity_seq"),
        sa.UniqueConstraint("entity_type", "value_index", name="uq_vault_entity_index"),
    )
    op.create_index("ix_pseudonym_vault_created_at", "pseudonym_vault", ["created_at"])

    op.create_table(
        "audit_log",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("ts", TS, nullable=False),
        sa.Column("username", sa.String(64)),
        sa.Column("role", sa.String(16)),
        sa.Column("action", sa.String(48), nullable=False),
        sa.Column("resource_id", sa.String(64)),
        sa.Column("detail", _json(), nullable=False),
        sa.Column("prompt_hash", sa.String(64)),
        sa.Column("model_version", sa.String(128)),
        sa.Column("validator_result", sa.String(32)),
        sa.Column("prev_hash", sa.String(64), nullable=False),
        sa.Column("row_hash", sa.String(64), nullable=False, unique=True),
    )
    op.create_index("ix_audit_log_ts", "audit_log", ["ts"])
    op.create_index("ix_audit_log_action", "audit_log", ["action"])
    op.create_index("ix_audit_log_username", "audit_log", ["username"])

    dialect = op.get_bind().dialect.name
    for stmt in append_only_statements(dialect):
        op.execute(stmt)
    if dialect == "postgresql":
        _grant_app_role()


def _grant_app_role() -> None:
    role = os.environ.get("APP_DB_USER", "ae_app")
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", role):
        raise ValueError(f"APP_DB_USER {role!r} is not a plain lower-case identifier")
    # the role name is checked against a strict identifier pattern above
    sql = f"""
        DO $$
        BEGIN
          IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
            GRANT SELECT, INSERT, UPDATE, DELETE
              ON users, alerts, explanations, pseudonym_vault TO {role};
            REVOKE UPDATE, DELETE, TRUNCATE ON audit_log FROM {role};
            GRANT SELECT, INSERT ON audit_log TO {role};
            GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {role};
          END IF;
        END $$;
        """  # noqa: S608
    op.execute(sql)


def downgrade() -> None:
    dialect = op.get_bind().dialect.name
    if dialect == "postgresql":
        op.execute("DROP TRIGGER IF EXISTS audit_log_no_update_delete ON audit_log")
        op.execute("DROP TRIGGER IF EXISTS audit_log_no_truncate ON audit_log")
        op.execute("DROP FUNCTION IF EXISTS audit_log_append_only()")
    for table in ("audit_log", "pseudonym_vault", "explanations", "alerts", "users"):
        op.drop_table(table)
