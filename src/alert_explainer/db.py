"""Database plumbing shared by the vault (Day 10) and the API (Day 11).

SQLAlchemy 2 with typed ORM models. PostgreSQL 16 (Docker Compose) is the real store; SQLite is
used by the tests and for a quick local run without Docker. The schema is created by Alembic
(``uv run alembic upgrade head``); ``create_all`` is only for tests and throwaway databases.

The audit log is append-only at the database level on both engines: a trigger refuses UPDATE and
DELETE (``AUDIT_APPEND_ONLY_DDL``). On PostgreSQL the app also connects as a role that has only
INSERT and SELECT on that table (see ``docker/postgres/init-app-role.sh``), so the trigger is the
second line of defence, not the only one.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.types import TypeDecorator


def utcnow() -> datetime:
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC datetimes on every engine (SQLite drops the zone otherwise)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: object) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime; use timezone-aware UTC")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: object) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class Base(DeclarativeBase):
    pass


def make_engine(url: str, echo: bool = False) -> Engine:
    """Engine for ``url``. In-memory SQLite gets a single shared connection (tests)."""
    if url.startswith("sqlite"):
        kwargs: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, echo=echo, **kwargs)

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return engine
    return create_engine(url, echo=echo, pool_pre_ping=True)


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """One transaction: commit on success, roll back on any exception."""
    session = factory()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def import_all_models() -> None:
    """Register every table on ``Base.metadata`` (for Alembic and ``create_all``)."""
    import alert_explainer.api.models
    import alert_explainer.privacy.vault  # noqa: F401


def create_all(engine: Engine) -> None:
    import_all_models()
    Base.metadata.create_all(engine)
