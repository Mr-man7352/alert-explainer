"""Day 11: the audit log is append-only and tamper-evident; user admin; retention; metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from alert_explainer.api.audit import verify_chain
from alert_explainer.api.retention import run_retention
from alert_explainer.db import session_scope
from tests.api.conftest import Api


def test_actions_are_logged_with_who_what_when(api: Api) -> None:
    api.get("/alerts", "viewer")
    api.get("/alerts/a-0000002", "viewer")
    api.post("/alerts/a-0000002/explain", "analyst")
    items = api.get("/audit?page_size=100", "admin").json()["items"]
    actions = [e["action"] for e in items]
    for expected in ("auth.login", "alert.list", "alert.view", "alert.explain"):
        assert expected in actions
    view = next(e for e in items if e["action"] == "alert.view")
    assert view["username"] == "viewer" and view["role"] == "viewer"
    assert view["resource_id"] == "a-0000002" and view["ts"].endswith("+00:00")
    # filters
    assert {e["action"] for e in api.get("/audit?action=alert.view", "admin").json()["items"]} == {
        "alert.view"
    }
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    assert api.get("/audit", "admin", params={"from": future}).json()["total"] == 0
    assert api.get("/audit", "admin", params={"from": "yesterday"}).status_code == 422


def test_update_and_delete_are_refused_by_the_database(api: Api) -> None:
    api.get("/alerts", "viewer")
    for stmt in ("UPDATE audit_log SET username = 'someone-else'", "DELETE FROM audit_log"):
        with (
            pytest.raises(DatabaseError, match="append-only"),
            session_scope(api.services.sessions) as s,
        ):
            s.execute(text(stmt))
    assert api.get("/audit/verify", "admin").json()["ok"] is True


def test_tampering_that_bypasses_the_trigger_breaks_the_chain(api: Api) -> None:
    api.get("/alerts", "viewer")
    api.get("/alerts", "analyst")
    with session_scope(api.services.sessions) as s:
        assert verify_chain(s).ok
        s.execute(text("DROP TRIGGER audit_log_no_update"))  # what a superuser could do
        s.execute(text("UPDATE audit_log SET username = 'nobody' WHERE action = 'alert.list'"))
    status = api.get("/audit/verify", "admin").json()
    assert status["ok"] is False and status["reason"] == "row content does not match its hash"


def test_user_management(api: Api) -> None:
    r = api.post(
        "/users",
        "admin",
        json={"username": "maria", "password": "long-enough-pass", "role": "analyst"},
    )
    assert r.status_code == 201 and r.json() == {
        "username": "maria",
        "role": "analyst",
        "disabled": False,
    }
    assert (
        api.post(
            "/users",
            "admin",
            json={"username": "maria", "password": "long-enough-pass", "role": "viewer"},
        ).status_code
        == 409
    )
    assert (
        api.post(
            "/users", "admin", json={"username": "x", "password": "short", "role": "viewer"}
        ).status_code
        == 422
    )
    assert (
        api.post(
            "/users",
            "admin",
            json={"username": "eve", "password": "long-enough-pass", "role": "root"},
        ).status_code
        == 422
    )
    login = api.client.post(
        "/auth/token", data={"username": "maria", "password": "long-enough-pass"}
    )
    assert login.status_code == 200 and login.json()["role"] == "analyst"
    assert api.patch("/users/maria", "admin", json={"role": "viewer"}).json()["role"] == "viewer"
    assert (
        api.patch("/users/admin", "admin", json={"disabled": True}).status_code == 409
    )  # last admin
    assert api.patch("/users/ghost", "admin", json={"disabled": True}).status_code == 404
    entries = api.get("/audit?action=user.update", "admin").json()["items"]
    assert entries[0]["detail"] == {"role": ["analyst", "viewer"]}
    assert "long-enough-pass" not in str(api.get("/audit?page_size=500", "admin").json())


def test_metrics(api: Api) -> None:
    api.post("/alerts/a-0000001/explain", "analyst")
    m = api.get("/metrics", "admin").json()
    assert m["alerts"]["total"] == 3 and m["alerts"]["by_severity"]["Critical"] == 1
    assert m["explanations"]["total"] == 1 and m["explanations"]["shown_validator_pass_rate"] == 1.0
    assert m["vault_entries"]["ip"] >= 3 and m["users_by_role"] == {
        "admin": 1,
        "analyst": 1,
        "viewer": 1,
    }


def test_retention_deletes_old_alerts_and_shreds_unused_vault_entries(api: Api) -> None:
    api.post("/alerts/a-0000001/explain", "analyst")
    svc = api.services
    before = sum(svc.vault.count().values())
    with session_scope(svc.sessions) as s:  # make one alert old
        s.execute(
            text(
                "UPDATE alerts SET created_at = '2000-01-01 00:00:00' WHERE alert_id = 'a-0000003'"
            )
        )
    later = datetime.now(UTC) + timedelta(days=31)
    r = run_retention(svc.sessions, svc.vault, days=30, now=later)
    # every alert and the explanation are older than 30 days at "later"
    assert r["alerts_deleted"] == 3 and r["explanations_deleted"] == 1
    assert r["vault_entries_shredded"] == before
    assert sum(svc.vault.count().values()) == 0
    assert api.get("/audit?action=retention.run", "admin").json()["total"] == 1
    assert api.get("/audit/verify", "admin").json()["ok"] is True
