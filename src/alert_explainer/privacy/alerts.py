"""Alerts at rest are pseudonymised too (privacy by design, blueprint §8).

The API stores an alert only after ``pseudonymise_alert``: identifiers become vault tokens, the
free-text ``context_text`` is redacted, and the IPs inside the CIC-IDS2017 ``Flow ID`` are
replaced. The ``alerts`` and ``explanations`` tables therefore hold no identifiers at all; the real
values exist only encrypted in the vault, and ``reveal`` (analyst role, audit-logged) is the one
way back.
"""

from __future__ import annotations

from typing import Any

from alert_explainer.explain.schemas import CONTEXT_TEXT_MAX, Alert
from alert_explainer.privacy.pseudonymise import (
    FIELD_ENTITY,
    Pseudonymiser,
    TokenMap,
    reveal_text,
)


def pseudonymise_alert(alert: Alert, pseudo: Pseudonymiser) -> Alert:
    update: dict[str, Any] = {}
    for name, entity in FIELD_ENTITY.items():
        value = getattr(alert, name)
        if value is not None:
            update[name] = pseudo.token(entity, str(value))
    if alert.context_text:
        update["context_text"] = pseudo.redact(alert.context_text)[:CONTEXT_TEXT_MAX]
    prov = alert.provenance
    if prov.flow_id:
        # "192.168.10.5-104.16.207.165-54865-443-6": the IPs go, the ports and protocol stay.
        parts = prov.flow_id.split("-")
        if len(parts) >= 2:
            parts[0], parts[1] = pseudo.token("ip", parts[0]), pseudo.token("ip", parts[1])
        update["provenance"] = prov.model_copy(update={"flow_id": "-".join(parts)})
    return alert.model_copy(update=update)


def reveal(obj: Any, tokens: TokenMap) -> tuple[Any, list[str]]:
    """Every token in every string of a JSON-like object → real value. Returns the tokens used."""
    revealed: set[str] = set()

    def walk(x: Any) -> Any:
        if isinstance(x, str):
            text, used = reveal_text(x, tokens)
            revealed.update(used)
            return text
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(obj), sorted(revealed)
