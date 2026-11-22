"""Alembic environment. URL: ``-x url=...``, else MIGRATION_DATABASE_URL, else the app's
DATABASE_URL (``Settings.database_url``)."""

from __future__ import annotations

import os

from alembic import context

from alert_explainer.config import get_settings
from alert_explainer.db import Base, import_all_models, make_engine

import_all_models()
target_metadata = Base.metadata


def database_url() -> str:
    x = context.get_x_argument(as_dictionary=True)
    return x.get("url") or os.environ.get("MIGRATION_DATABASE_URL") or get_settings().database_url


def run_offline() -> None:
    context.configure(url=database_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    connectable = context.config.attributes.get("connection")
    if connectable is not None:  # tests pass a connection
        context.configure(connection=connectable, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = make_engine(database_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_offline()
else:
    run_online()
