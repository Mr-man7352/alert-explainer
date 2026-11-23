"""Day 13: the Streamlit dashboard, driven with Streamlit's AppTest against the real API app.

The UI's HTTP client is swapped for FastAPI's TestClient, so every click goes through the same
auth, role checks and audit log as in production.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from streamlit.testing.v1 import AppTest

from alert_explainer.api.models import AuditLog
from alert_explainer.db import session_scope
from alert_explainer.ui import client as ui_client
from alert_explainer.ui.dashboard import plain
from tests.api.conftest import PASSWORD, Api

APP = str(Path(__file__).resolve().parents[2] / "src" / "alert_explainer" / "ui" / "dashboard.py")


@pytest.fixture
def ui(api: Api, monkeypatch: pytest.MonkeyPatch) -> Api:
    monkeypatch.setattr(ui_client, "make_http", lambda base_url: api.client)
    return api


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def _login(role: str, password: str = PASSWORD) -> AppTest:
    at = _app()
    at.text_input(key="login_username").input(role)
    at.text_input(key="login_password").input(password)
    at.button[0].click().run()
    return at


def _text(at: AppTest) -> str:
    parts: list[Any] = [*at.markdown, *at.caption, *at.info, *at.warning, *at.error, *at.success]
    return "\n".join(str(p.value) for p in parts)


def _audit_count(api: Api, action: str) -> int:
    with session_scope(api.services.sessions) as s:
        return (
            s.scalar(select(func.count()).select_from(AuditLog).where(AuditLog.action == action))
            or 0
        )


def test_login_page_and_bad_password(ui: Api) -> None:
    at = _login("analyst", "not the password")
    assert not at.exception
    assert any("Incorrect username or password" in e.value for e in at.error)
    assert "token" not in at.session_state


def test_viewer_sees_the_manager_view_only(ui: Api) -> None:
    ui.post("/alerts/a-0000001/explain", "analyst")
    at = _login("viewer")
    assert not at.exception and at.session_state["role"] == "viewer"
    assert len(at.dataframe) == 1  # the alert list
    assert at.selectbox(key="chosen_alert").value  # the newest alert opens by default
    at.selectbox(key="chosen_alert").select("a-0000001").run()
    text = _text(at)
    assert "What happened" in text and "Recommended action" in text
    assert not at.tabs and not at.checkbox  # no analyst view, no reveal
    assert [r.value for r in at.radio] == ["Alerts"]


def test_analyst_explains_and_reveals_once(ui: Api) -> None:
    at = _login("analyst")
    at.selectbox(key="chosen_alert").select("a-0000002").run()
    assert "Not explained yet" in _text(at)
    at.button(key="explain:a-0000002").click().run()
    assert not at.exception
    assert len(at.tabs) == 3 and "Shown:" in _text(at)
    assert at.button(key="reveal:a-0000002").disabled
    at.checkbox(key="confirm:a-0000002").check().run()
    at.button(key="reveal:a-0000002").click().run()
    assert any("recorded in the audit log" in w.value for w in at.warning)
    assert at.session_state["revealed"]["alert_id"] == "a-0000002"
    at.radio(key="nav").set_value("Alerts").run()  # any rerun reuses the held reveal
    assert _audit_count(ui, "alert.reveal") == 1
    at.selectbox(key="chosen_alert").select("a-0000001").run()  # another alert drops it
    assert "revealed" not in at.session_state
    assert _audit_count(ui, "alert.reveal") == 1


def test_admin_pages(ui: Api) -> None:
    at = _login("admin")
    assert list(at.radio(key="nav").options) == ["Alerts", "Audit log", "System"]
    at.radio(key="nav").set_value("Audit log").run()
    assert not at.exception and len(at.dataframe) == 1
    at.button(key="verify").click().run()
    assert any("Chain intact" in s.value for s in at.success)
    at.radio(key="nav").set_value("System").run()
    assert not at.exception and at.metric[0].value == "3"


def test_expired_session_signs_out(ui: Api) -> None:
    at = _login("viewer")
    at.session_state["expires_at"] = time.time() - 1
    at.run()
    assert "token" not in at.session_state
    assert any("expired" in i.value for i in at.info)


def test_revoked_token_signs_out(ui: Api) -> None:
    at = _login("viewer")
    ui.patch("/users/viewer", "admin", json={"disabled": True})
    at.run()
    assert "token" not in at.session_state


def test_sign_out_clears_the_session(ui: Api) -> None:
    at = _login("analyst")
    at.button(key="signout").click().run()
    assert "token" not in at.session_state and "role" not in at.session_state


@pytest.mark.parametrize(
    "text",
    [
        "[click](http://evil.example)",
        "![x](http://evil.example/p.png)",
        "**bold** <b>x</b>",
        "`code`",
    ],
)
def test_plain_escapes_markdown(text: str) -> None:
    out = plain(text)
    for ch in "[]()!*<>`":
        assert ch not in out.replace("\\" + ch, "")
