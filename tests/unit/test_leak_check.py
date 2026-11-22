"""Day 10 "done when": the privacy check plants identifiers and finds none in the LLM messages."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from alert_explainer.data.inventory import build_inventory
from alert_explainer.privacy.leak_check import (
    find_leaks,
    leak_values,
    plant_context,
    run_privacy_check,
)
from tests.unit.explain_fixtures import _alert, make_kb

INVENTORY = build_inventory([f"192.168.10.{i}" for i in (3, 5, 8, 9, 12, 50, 51)], seed=11)


def _alerts(path: Path) -> Path:
    victims = [a for a in INVENTORY.assets.values() if a.ip.startswith("192.168.10.")]
    alerts = [
        _alert(
            fam,
            alert_id=f"a-{i:07d}",
            dst_ip=v.ip,
            dst_host=v.hostname,
            dst_owner=v.owner_username,
            src_ip="172.16.0.1" if i % 2 else "205.174.165.73",
        ).model_dump(mode="json")
        for i, (fam, v) in enumerate(
            zip(["PortScan", "DoS", "BruteForce", "WebAttack"] * 3, victims * 2, strict=False)
        )
    ]
    path.write_text(json.dumps(alerts))
    return path


def test_planted_context_contains_identifiers() -> None:
    a = _alert("PortScan", dst_ip="192.168.10.50")
    text = plant_context(a, INVENTORY, random.Random(0))
    assert len(text) <= 300
    assert len(find_leaks(text, leak_values(a, INVENTORY))) >= 3


@pytest.mark.parametrize("backend", ["regex", "presidio"])
def test_privacy_check_finds_no_leak(tmp_path: Path, backend: str) -> None:
    r = run_privacy_check(
        _alerts(tmp_path / "alerts.json"), INVENTORY, make_kb(), tmp_path, backend
    )
    assert r["alerts"] > 0 and r["identifiers_planted"] > r["alerts"]
    assert r["alerts_with_a_leak"] == 0 and r["leaked_values"] == 0
    assert (tmp_path / "privacy_check.md").exists()
