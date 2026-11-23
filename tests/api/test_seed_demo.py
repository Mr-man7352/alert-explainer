"""Day 13: `ae seed-demo` creates the demo users and alerts once, idempotently, pseudonymised."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import func, select

from alert_explainer.api.models import AlertRecord, AuditLog, ExplanationRow, User
from alert_explainer.cli import main
from alert_explainer.db import make_engine, session_factory

SUITE = Path(__file__).resolve().parents[1] / "injection"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    (data / "alerts").mkdir(parents=True)
    (data / "attack").mkdir()
    shutil.copy(SUITE / "alerts.json", data / "alerts" / "alerts_lgbm.json")
    shutil.copy(SUITE / "kb_subset.json", data / "attack" / "kb.json")
    db = f"sqlite:///{tmp_path / 'app.db'}"
    for k, v in {
        "AE_DATA_DIR": str(data),
        "AE_DATABASE_URL": db,
        "MIGRATION_DATABASE_URL": db,
        "AE_JWT_SECRET": "x" * 64,
        "AE_FERNET_KEY": Fernet.generate_key().decode(),
        "AE_PSEUDONYMISER_BACKEND": "regex",
    }.items():
        monkeypatch.setenv(k, v)
    main(["init-db"])
    return tmp_path


def _counts(tmp: Path) -> dict[str, int]:
    sessions = session_factory(make_engine(f"sqlite:///{tmp / 'app.db'}"))
    with sessions() as s:
        return {
            m.__name__: s.scalar(select(func.count()).select_from(m)) or 0
            for m in (User, AlertRecord, ExplanationRow, AuditLog)
        }


def test_without_a_password_nothing_is_created(
    env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AE_DEMO_PASSWORD", "")  # also overrides a developer's own .env
    main(["seed-demo"])
    assert "not set" in capsys.readouterr().out
    assert _counts(env)["User"] == 0


def test_seed_is_idempotent_and_pseudonymised(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AE_DEMO_PASSWORD", "demo-password-123")
    main(["seed-demo", "--explain-template", "3"])
    first = _counts(env)
    assert first["User"] == 3 and first["AlertRecord"] == 6 and first["ExplanationRow"] == 3
    main(["seed-demo", "--explain-template", "3"])  # second run: only the 3 unexplained left
    second = _counts(env)
    assert second["User"] == 3 and second["AlertRecord"] == 6 and second["ExplanationRow"] == 6
    sessions = session_factory(make_engine(f"sqlite:///{env / 'app.db'}"))
    alerts = json.loads((SUITE / "alerts.json").read_text())
    real = {a[k] for a in alerts for k in ("src_ip", "dst_ip", "dst_host") if a.get(k)}
    with sessions() as s:
        stored = json.dumps([r.data for r in s.scalars(select(AlertRecord))])
        assert not any(v in stored for v in real)
        sources = set(s.scalars(select(ExplanationRow.source)))
    assert sources == {"template"}


def test_password_is_read_from_the_env_file(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bug of 23 Nov: AE_DEMO_PASSWORD in .env was ignored outside Docker."""
    monkeypatch.delenv("AE_DEMO_PASSWORD", raising=False)
    (env / ".env").write_text("AE_DEMO_PASSWORD=from-the-env-file-1\n")
    monkeypatch.chdir(env)  # Settings reads .env from the working directory
    main(["seed-demo"])
    assert _counts(env)["User"] == 3
