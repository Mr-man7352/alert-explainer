"""Shared fixtures for the Day 8–9 explanation tests: a mini KB, alerts and a good answer."""

from __future__ import annotations

import json
import re
from typing import Any

from alert_explainer.explain.attack_kb import KnowledgeBase, parse_bundle
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.llm import LLMError, LLMInfo, Messages
from alert_explainer.explain.retrieve import TechniqueRef
from tests.unit.test_attack_kb import mini_bundle
from tests.unit.test_retrieve import _alert

REAL_VALUES = {"172.16.0.1", "192.168.10.50", "web-01", "j.smith"}
__all__ = [
    "REAL_VALUES",
    "FakeLLM",
    "ScriptedLLM",
    "_alert",
    "good_answer",
    "make_kb",
    "payload_from",
]


def make_kb() -> KnowledgeBase:
    return parse_bundle(mini_bundle())


def good_answer(payload: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """What a well-behaved model returns for ``_alert("BruteForce")``-style payloads."""
    tid = payload["allowed_techniques"][0]
    feats = payload["top_features"]
    return {
        "manager": {
            "headline": f"Repeated login attempts against {payload['dst_host']}",
            "what_happened": (
                f"A computer made many quick login attempts against {payload['dst_host']}. "
                "The pattern matches someone guessing a password, which can cause high load."
            ),
            "business_impact": "If a password is guessed, an attacker could log in as a member of staff.",
            "recommended_action": "Ask the security team to block the source and reset passwords for affected accounts.",
            "severity_echo": payload["severity"],
        },
        "analyst": {
            "summary": (
                f"{payload['family']} traffic from {payload['src_ip']} to {payload['dst_ip']} "
                f"on port {payload['dst_port']}/{payload['protocol']}, {payload['severity']} severity."
            ),
            "evidence": [
                {"feature": f["name"], "value": f["value"], "why_it_matters": "Unusual for normal traffic."}
                for f in feats[:2]
            ],
            "technique_id": tid,
            "technique_name": names[tid],
            "investigation_steps": [
                f"Review authentication logs on {payload['dst_host']}.",
                "Check whether any login succeeded after the failures.",
                "Upgrade the service and block the source if the attack is confirmed.",
            ],
            "false_positive_considerations": "A user mistyping a password could look similar; it may be benign.",
        },
    }  # fmt: skip


def payload_from(messages: Messages) -> dict[str, Any]:
    user = messages[1]["content"]
    m = re.search(r"<ALERT_DATA>\n(.*?)\n</ALERT_DATA>", user, re.S)
    assert m is not None
    return json.loads(m.group(1))


def names_from(messages: Messages) -> dict[str, str]:
    m = re.search(r"<REFERENCE_DATA>\n(.*?)\n</REFERENCE_DATA>", messages[1]["content"], re.S)
    assert m is not None
    return {t["id"]: t["name"] for t in json.loads(m.group(1))}


class ScriptedLLM:
    """Returns the given responses in order (an Exception instance is raised)."""

    def __init__(self, *responses: str | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[Messages] = []

    def info(self) -> LLMInfo:
        return LLMInfo("fake", "scripted", "sha256:abc")

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        self.calls.append(messages)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeLLM:
    """Answers with the template for the prompt's ALERT_DATA; every Nth first attempt invents an IP."""

    def __init__(self, invent_ip_every: int = 0) -> None:
        self.n = 0
        self.invent_ip_every = invent_ip_every

    def info(self) -> LLMInfo:
        return LLMInfo("fake", "template-echo")

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        if not messages:
            raise LLMError("no messages")
        first = len(messages) == 2  # a retry appends the answer and the feedback
        self.n += first
        payload, names = payload_from(messages), names_from(messages)
        refs = [
            TechniqueRef(t, n, (), "", (), (), "", "mapping")
            for t, n in names.items()
            if t in payload["allowed_techniques"]
        ]
        answer = json.loads(template_explanation(payload, refs).model_dump_json())
        if first and self.invent_ip_every and self.n % self.invent_ip_every == 0:
            answer["analyst"]["summary"] += " Also seen from 10.66.66.66."
        return json.dumps(answer)
