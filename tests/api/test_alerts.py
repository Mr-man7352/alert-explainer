"""Day 11: alert views by role, reveal, explanation, and privacy at rest."""

from __future__ import annotations

import json
import threading

from sqlalchemy import text

from alert_explainer.db import session_scope
from alert_explainer.explain.llm import LLMError
from alert_explainer.privacy.leak_check import find_leaks
from tests.api.conftest import INVENTORY, WEB, Api
from tests.unit.explain_fixtures import ScriptedLLM

ALL_VALUES = {
    "ip": {a.ip for a in INVENTORY.assets.values()},
    "term": {
        t
        for a in INVENTORY.assets.values()
        for t in (a.hostname, a.owner_username, a.owner_email, a.owner_name)
    },
}


def test_list_filter_and_paginate(api: Api) -> None:
    page = api.get("/alerts", "viewer").json()
    assert page["total"] == 3 and len(page["items"]) == 3
    assert {i["family"] for i in page["items"]} == {"PortScan", "DoS", "BruteForce"}
    assert api.get("/alerts?severity=Critical", "viewer").json()["total"] == 1
    assert api.get("/alerts?family=DoS", "viewer").json()["items"][0]["alert_id"] == "a-0000002"
    two = api.get("/alerts?page=2&page_size=2", "viewer").json()
    assert len(two["items"]) == 1 and two["page"] == 2
    assert api.get("/alerts?severity=Extreme", "viewer").status_code == 422
    assert api.get("/alerts?family=x'%20OR%201=1", "viewer").status_code == 422
    assert api.get("/alerts/a-9999999", "viewer").status_code == 404


def test_views_depend_on_role(api: Api) -> None:
    assert api.post("/alerts/a-0000001/explain", "analyst").status_code == 200
    viewer = api.get("/alerts/a-0000001", "viewer").json()
    assert viewer["view"] == "manager" and viewer["manager"]["headline"]
    assert viewer["analyst"] is None and viewer["alert_data"] is None
    admin = api.get("/alerts/a-0000001", "admin").json()
    assert admin["view"] == "manager" and admin["analyst"] is None
    analyst = api.get("/alerts/a-0000001", "analyst").json()
    assert analyst["view"] == "analyst" and analyst["analyst"]["investigation_steps"]
    data = analyst["alert_data"]
    assert data["dst_host"].startswith("HOST_") and data["dst_ip"].startswith("IP_")
    assert "true_label" not in data["provenance"]  # ground truth is never served
    assert find_leaks(json.dumps(analyst), ALL_VALUES) == []


def test_reveal_returns_real_values_and_is_audited(api: Api) -> None:
    api.post("/alerts/a-0000001/explain", "analyst")
    r = api.get("/alerts/a-0000001?reveal=true", "analyst").json()
    assert r["revealed"] is True
    assert r["alert_data"]["dst_ip"] == WEB.ip and r["alert_data"]["dst_host"] == WEB.hostname
    assert WEB.owner_username in r["alert_data"]["context_text"]  # the full name maps to the user
    assert r["alert_data"]["provenance"]["flow_id"].startswith(f"172.16.0.1-{WEB.ip}-")
    entry = api.get("/audit?action=alert.reveal", "admin").json()["items"][0]
    assert entry["username"] == "analyst" and entry["resource_id"] == "a-0000001"
    assert set(entry["detail"]["revealed_tokens"]) == set(r["revealed_tokens"])
    assert find_leaks(json.dumps(entry), ALL_VALUES) == []  # tokens in the log, never values


def test_nothing_identifying_is_stored_outside_the_vault(api: Api) -> None:
    api.post("/alerts/a-0000001/explain", "analyst")
    api.get("/alerts/a-0000001?reveal=true", "analyst")
    with session_scope(api.services.sessions) as s:
        for table in ("alerts", "explanations", "audit_log", "users"):
            rows = s.execute(text(f"SELECT * FROM {table}")).all()  # noqa: S608 - fixed names
            blob = json.dumps([[str(v) for v in row] for row in rows])
            assert find_leaks(blob, ALL_VALUES) == [], table
        vault = s.execute(text("SELECT value_encrypted FROM pseudonym_vault")).all()
    assert len(vault) >= 4
    assert find_leaks(json.dumps([str(v[0]) for v in vault]), ALL_VALUES) == []


def test_explain_records_model_prompt_and_validator(api: Api) -> None:
    r = api.post("/alerts/a-0000002/explain?audience=manager", "analyst").json()
    assert r["view"] == "manager" and r["analyst"] is None
    meta = r["explanation"]
    assert meta["source"] == "llm" and meta["validator_passed"] and meta["attempts"] == 1
    entry = api.get("/audit?action=alert.explain", "admin").json()["items"][0]
    assert entry["prompt_hash"] == meta["prompt_hash"] and entry["validator_result"] == "pass"
    assert entry["model_version"].startswith("template-echo")
    assert api.get("/alerts?family=DoS", "viewer").json()["items"][0]["explained"] is True


def test_explain_falls_back_to_the_template_when_the_llm_misbehaves(api: Api) -> None:
    api.llm_holder["llm"] = ScriptedLLM('{"not": "an explanation"}', LLMError("down"))
    api.services._cache.pop("explainer", None)
    r = api.post("/alerts/a-0000003/explain", "analyst").json()
    assert r["explanation"]["source"] == "template" and r["explanation"]["validator_passed"]
    assert r["explanation"]["first_attempt_failures"] == ["schema"]
    assert r["manager"]["severity_echo"] == "Critical"


def test_explain_answers_503_when_the_llm_is_busy(api: Api) -> None:
    api.services.llm_slot.acquire()
    try:
        r = api.post("/alerts/a-0000001/explain", "analyst")
        assert r.status_code == 503 and r.headers["retry-after"] == "30"
    finally:
        api.services.llm_slot.release()
    assert isinstance(api.services.llm_slot, type(threading.Semaphore(1)))


def test_explain_is_rate_limited(make_api) -> None:  # type: ignore[no-untyped-def]
    api = make_api(rate_limit_explain="2/minute")
    codes = [api.post("/alerts/a-0000002/explain", "analyst").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
