"""Day 11: the Alembic migration builds the same schema as the models, with the audit triggers.

PostgreSQL-only behaviour (the app role's grants, the PL/pgSQL trigger) is checked by
``test_postgres_audit_log_is_append_only`` when ``AE_TEST_POSTGRES_URL`` points at a database
(``make test-postgres`` after ``make db-up``); it is skipped otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import DatabaseError

from alert_explainer.config import PROJECT_ROOT
from alert_explainer.db import Base, import_all_models


def _config(url: str) -> Config:
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    cfg.cmd_opts = None
    os.environ["MIGRATION_DATABASE_URL"] = url
    return cfg


@pytest.fixture
def migrated(tmp_path: Path):  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'app.db'}"
    command.upgrade(_config(url), "head")
    yield url
    os.environ.pop("MIGRATION_DATABASE_URL", None)


def test_migration_matches_the_models(migrated: str) -> None:
    import_all_models()
    engine = create_engine(migrated)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []
    names = set(inspect(engine).get_table_names())
    assert {"users", "alerts", "explanations", "pseudonym_vault", "audit_log"} <= names


def test_migrated_audit_log_is_append_only(migrated: str) -> None:
    engine = create_engine(migrated)
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO audit_log (ts, action, detail, prev_hash, row_hash) "
            "VALUES ('2026-11-22 10:00:00', 'test', '{}', 'a', 'b')"
        ))  # fmt: skip
    for stmt in ("UPDATE audit_log SET action = 'x'", "DELETE FROM audit_log"):
        with pytest.raises(DatabaseError, match="append-only"), engine.begin() as conn:
            conn.execute(text(stmt))


def test_downgrade_removes_everything(migrated: str) -> None:
    command.downgrade(_config(migrated), "base")
    assert set(inspect(create_engine(migrated)).get_table_names()) <= {"alembic_version"}


@pytest.mark.skipif(not os.environ.get("AE_TEST_POSTGRES_URL"), reason="needs PostgreSQL")
def test_postgres_audit_log_is_append_only() -> None:
    """Run as the *app* role (APP_DB_USER): it may insert and read audit rows, never change them."""
    engine = create_engine(os.environ["AE_TEST_POSTGRES_URL"])
    with engine.connect() as conn:  # INSERT is allowed; rolled back so the real chain is untouched
        trans = conn.begin()
        conn.execute(text(
            "INSERT INTO audit_log (ts, action, detail, prev_hash, row_hash) "
            "VALUES (now(), 'postgres.test', '{}', 'p', md5(random()::text))"
        ))  # fmt: skip
        trans.rollback()
    for stmt in ("UPDATE audit_log SET action = 'x'", "DELETE FROM audit_log",
                 "TRUNCATE audit_log"):  # fmt: skip
        with pytest.raises(DatabaseError), engine.begin() as conn:
            conn.execute(text(stmt))
