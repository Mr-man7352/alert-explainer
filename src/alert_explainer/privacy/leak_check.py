"""Day 10 "done when": no inventory value reaches the LLM payload. ``uv run ae privacy-check``.

CIC-IDS2017 flows have no free text, so for the check every alert gets a synthetic
``context_text`` that plants identifiers the way real logs carry them, including evasions:
upper case, a fully qualified hostname, a full name, an e-mail, zero-padded and full-width IPs,
an IPv4-mapped IPv6 address, a Cyrillic look-alike letter in a hostname, and an external IP that
is in no inventory. The alert then goes through the real explainer path up to the LLM call
(``Explainer.prepare``: retrieval, payload, prompt) and the **exact messages that would be sent**
are scanned for every inventory value (IP, hostname, username, full name, e-mail) and the
alert's own IPs.

Reported: planted identifiers, leaks (target 0), what Presidio caught versus what only the
regex safety net caught, and the time the redaction adds per alert.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from alert_explainer.data.inventory import Asset, Inventory
from alert_explainer.explain.attack_kb import KnowledgeBase
from alert_explainer.explain.explainer import Explainer
from alert_explainer.explain.schemas import Alert
from alert_explainer.privacy.pseudonymise import (
    IPV4_CANDIDATE,
    Pseudonymiser,
    fold,
    parse_ipv4,
)

FULLWIDTH = str.maketrans("0123456789.", "０１２３４５６７８９．")
CYRILLIC_E = "е"  # U+0435, looks like Latin "e"


def _pad(ip: str) -> str:
    return ".".join(f"{int(o):03d}" for o in ip.split("."))


def _cyrillic(host: str) -> str:
    return host.replace("e", CYRILLIC_E, 1) if "e" in host else host.replace("o", "о", 1)


def plant_context(alert: Alert, inventory: Inventory, rng: random.Random) -> str:
    """Synthetic log text carrying this alert's identifiers (and a stranger's), ≤ 300 chars."""
    assets = list(inventory.assets.values())
    victim = inventory.get(alert.dst_ip) or inventory.get(alert.src_ip) or rng.choice(assets)
    other: Asset = rng.choice(assets)
    external = (
        f"{rng.randint(11, 99)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    )
    templates = [
        f"auth fail user={victim.owner_username} host={victim.hostname.upper()} src={alert.src_ip}",
        f"ticket from {victim.owner_name} ({victim.owner_email}): {victim.hostname}.corp.example slow",
        f"peer {_pad(alert.dst_ip)} via ::ffff:{alert.src_ip}; seen {external}",
        f"UA: Mozilla/5.0 ({_cyrillic(other.hostname)}) {alert.src_ip.translate(FULLWIDTH)}",
        f"cc {other.owner_email}, {other.owner_name} on {other.hostname}",
    ]
    rng.shuffle(templates)
    text = ""
    for t in templates:
        if len(text) + len(t) + 3 > 300:
            break
        text = f"{text} | {t}" if text else t
    return text


def leak_values(alert: Alert, inventory: Inventory) -> dict[str, set[str]]:
    values: dict[str, set[str]] = {"ip": {alert.src_ip, alert.dst_ip}, "term": set()}
    for a in inventory.assets.values():
        values["ip"].add(a.ip)
        values["term"].update({a.hostname, a.owner_username, a.owner_email, a.owner_name})
    return values


def find_leaks(text: str, values: dict[str, set[str]]) -> list[str]:
    """Identifiers present in ``text`` (case-insensitive, after folding; IPs in any padding)."""
    folded = fold(text)
    found = {
        ip
        for m in IPV4_CANDIDATE.finditer(folded)
        if (ip := parse_ipv4(m.group())) is not None and ip in values["ip"]
    }
    for v in values["term"]:
        pat = r"\s+".join(re.escape(w) for w in v.split())
        if re.search(rf"(?<![A-Za-z0-9_.\-]){pat}(?![A-Za-z0-9_\-])", folded, re.IGNORECASE):
            found.add(v)
    return sorted(found)


def run_privacy_check(
    alerts_path: Path,
    inventory: Inventory,
    kb: KnowledgeBase,
    reports_dir: Path,
    backend: str = "presidio",
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)  # synthetic test text, not security  # nosec B311
    alerts = [Alert.model_validate(a) for a in json.loads(alerts_path.read_text())]
    pseudo = Pseudonymiser(inventory=inventory, backend=backend)  # type: ignore[arg-type]
    explainer = Explainer(kb, None, tokens=pseudo)
    explainer.prepare(alerts[0])  # load spaCy before timing
    pseudo.stats.by_entity.clear()
    pseudo.stats.safety_net.clear()
    pseudo.stats.texts = 0
    leaks: Counter[str] = Counter()
    leaking_alerts: list[str] = []
    times_ms: list[float] = []
    planted = 0
    for alert in alerts:
        context = plant_context(alert, inventory, rng)
        planted += len(find_leaks(context, leak_values(alert, inventory)))
        with_text = alert.model_copy(update={"context_text": context})
        t0 = time.perf_counter()
        _, _payload, messages = explainer.prepare(with_text)
        times_ms.append((time.perf_counter() - t0) * 1000)
        sent = json.dumps(messages, ensure_ascii=False)
        found = find_leaks(sent, leak_values(alert, inventory))
        if found:
            leaks.update(found)
            leaking_alerts.append(alert.alert_id)
    result = {
        "backend": backend,
        "alerts": len(alerts),
        "identifiers_planted": planted,
        "alerts_with_a_leak": len(leaking_alerts),
        "leaked_values": len(leaks),
        "leaking_alert_ids": leaking_alerts[:20],
        "redaction": pseudo.stats.as_dict(),
        "prepare_ms": {
            "median": round(statistics.median(times_ms), 2),
            "p95": round(sorted(times_ms)[int(0.95 * (len(times_ms) - 1))], 2),
            "includes": "retrieval + payload (structured tokens + free-text redaction) + prompt",
        },
        "seed": seed,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "privacy_check.json").write_text(json.dumps(result, indent=2) + "\n")
    r = pseudo.stats.as_dict()
    prep = result["prepare_ms"]
    assert isinstance(prep, dict)  # noqa: S101 - for the type checker
    (reports_dir / "privacy_check.md").write_text(
        "# Privacy check: identifiers reaching the LLM\n\n"
        f"Generated by `uv run ae privacy-check` (backend `{backend}`). Every alert gets synthetic "
        "log text that plants its identifiers (and evasions: upper case, FQDN, full name, e-mail, "
        "zero-padded, full-width and IPv4-mapped IPs, a Cyrillic look-alike letter). The exact "
        "messages the explainer would send are then scanned for every inventory value.\n\n"
        "| Measure | Value |\n|---|---|\n"
        f"| Alerts | {result['alerts']} |\n"
        f"| Identifiers planted | {planted} |\n"
        f"| **Alerts whose LLM messages contain an identifier** | **{len(leaking_alerts)}** |\n"
        f"| Distinct identifiers leaked | {len(leaks)} |\n"
        f"| Redacted, by type | {r['redacted_by_entity']} |\n"
        f"| Caught only by the regex safety net | {r['caught_only_by_safety_net'] or 'none'} |\n"
        f"| Prepare time per alert, median / p95 | {prep['median']} / {prep['p95']} ms |\n"
    )
    return result
