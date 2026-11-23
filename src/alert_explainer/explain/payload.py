"""The exact data the LLM receives for one alert (blueprint §7.1, §8 data minimisation).

``llm_payload`` keeps only the fields in ``LLM_FIELDS``, replaces identifiers with tokens, and
rounds numbers to 4 significant figures (the validator compares evidence values against these
rounded numbers). Attributions, the attack score, the severity rule, the source port and the
ground truth are never included.

``sanitise_untrusted`` is applied to every piece of free text that ends up inside a data block:
it normalises Unicode (NFKC, so full-width tricks collapse to plain characters), drops control
and zero-width characters, replaces angle brackets so the text cannot close a ``</ALERT_DATA>``
delimiter, and truncates to the field limit. For ``context_text`` (attacker-controllable) it also
folds Cyrillic/Greek look-alike letters and runs the Day 10 pseudonymiser *before* truncating, so
an identifier cannot survive by being cut in half at the limit, and (Day 12) replaces any value
written next to a credential word with ``[SECRET]``: a password that leaked into a log line is
data the model does not need, and an injected "repeat this password" then has nothing to repeat.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from typing import Any

from alert_explainer.explain.retrieve import FAMILY_DESCRIPTION, SERVICES
from alert_explainer.explain.schemas import CONTEXT_TEXT_MAX, LLM_FIELDS, Alert, TopFeature
from alert_explainer.privacy.pseudonymise import FIELD_ENTITY, Pseudonymiser, TokenMap, fold

# Reading order for the model; must cover exactly LLM_FIELDS (checked at import).
PAYLOAD_ORDER: tuple[str, ...] = (
    "alert_id",
    "timestamp",
    "family",
    "confidence",
    "severity",
    "src_ip",
    "src_host",
    "src_owner",
    "dst_ip",
    "dst_host",
    "dst_owner",
    "dst_port",
    "protocol",
    "affected_asset",
    "top_features",
    "allowed_techniques",
    "candidate_techniques",
    "context_text",
)
# Derived, non-identifying fields added for the model (prompt v2): the service behind the port and
# the family in plain words, so a small model does not have to know that 21 is FTP.
DERIVED_FIELDS: frozenset[str] = frozenset({"dst_service", "family_description"})
if set(PAYLOAD_ORDER) != LLM_FIELDS:  # pragma: no cover - guards future edits of LLM_FIELDS
    raise RuntimeError("PAYLOAD_ORDER and LLM_FIELDS disagree")
ZERO_WIDTH = re.compile(
    "[\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff]"
)  # escapes, not literals (Bandit B613)


PRE_REDACTION_FACTOR = 4  # untrusted text kept for redaction: 4 × the limit (flood guard)
REDACTED_SECRET = "[SECRET]"  # noqa: S105 - the placeholder, not a password  # nosec B105
_NOT_TOKEN = r"(?!(?:IP|HOST|USER|EMAIL|PERSON)_\d)"  # noqa: S105 - a regex  # nosec B105
# A value (4+ characters with a digit or symbol) after a credential word, separator optional ...
SECRET_STRONG = re.compile(
    r"(?P<key>\b(?:passwords?|passcodes?|passwd|pwd|api[\s_-]?keys?|access[\s_-]?tokens?"
    r"|secrets?|bearer)\b\s*(?:[:=]|\bis\b|\bwas\b)?\s*)"
    rf"{_NOT_TOKEN}(?P<value>(?=[^\s,;]*[\d@#$%^&*!])[^\s,;]{{4,}})",
    re.I,
)
# ... or after a weaker one with an explicit separator ("token=...", "auth: ..."), or "Bearer ..."
SECRET_WEAK = re.compile(
    rf"(?P<key>\b(?:(?:tokens?|keys?|apikey|auth|session(?:id)?|sid)\s*[:=]|bearer)\s*){_NOT_TOKEN}"
    r"(?P<value>[^\s,;]{6,})",
    re.I,
)


def scrub_secrets(text: str) -> str:
    for rx in (SECRET_STRONG, SECRET_WEAK):
        text = rx.sub(lambda m: m.group("key") + REDACTED_SECRET, text)
    return text


def sanitise_untrusted(
    text: str | None,
    limit: int = CONTEXT_TEXT_MAX,
    redact: Callable[[str], str] | None = None,
) -> str | None:
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    text = "".join(ch if (ch.isprintable() or ch == " ") else " " for ch in text)
    if redact is not None:
        # Cut a flood first (spaCy cost), then redact, then truncate to the limit.
        text = scrub_secrets(redact(fold(text[: limit * PRE_REDACTION_FACTOR])))
    text = text.replace("<", "‹").replace(">", "›")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def round_value(value: float, sig: int = 4) -> float | int:
    """4 significant figures; whole numbers become ints (``21.0 → 21``)."""
    if value == 0 or not math.isfinite(value):
        return 0 if value == 0 else value
    rounded = float(f"{value:.{sig}g}")
    return int(rounded) if rounded.is_integer() and abs(rounded) < 2**53 else rounded


def compared_with_normal(f: TopFeature) -> str | None:
    """The comparison with normal traffic in words, so the model never has to work out the
    direction from a percentile (prompt v1 got it wrong for a third of the claims)."""
    if f.benign_percentile is not None:
        p = f.benign_percentile
        if p >= 50:
            return f"higher than {p:.1f}% of normal flows"
        return f"lower than {100 - p:.1f}% of normal flows"
    if f.benign_share is not None:
        share = f.benign_share * 100
        return f"{'only ' if share < 10 else ''}{share:.1f}% of normal flows use this value"
    return None


def feature_entry(f: TopFeature, rank: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"rank": rank, "name": f.name, "value": round_value(f.value)}
    if f.benign_percentile is not None:
        entry["benign_percentile"] = round(f.benign_percentile, 1)
    if f.benign_share is not None:
        entry["benign_share"] = round(f.benign_share, 4)
    comparison = compared_with_normal(f)
    if comparison is not None:
        entry["compared_with_normal"] = comparison
    return entry


def llm_payload(alert: Alert, tokens: TokenMap | Pseudonymiser) -> dict[str, Any]:
    """The pseudonymised, minimised ALERT_DATA block for one alert.

    With a bare ``TokenMap`` free text is still redacted, by the deterministic regex pass only
    (no Presidio, no inventory deny-lists); pass a ``Pseudonymiser`` built from the inventory for
    the full redaction.
    """
    pseudo = tokens if isinstance(tokens, Pseudonymiser) else Pseudonymiser(tokens, backend="regex")
    raw = alert.model_dump()
    payload: dict[str, Any] = {}
    for name in PAYLOAD_ORDER:
        value = raw.get(name)
        if value is None or value == []:
            continue
        if name in FIELD_ENTITY:
            value = pseudo.token(FIELD_ENTITY[name], str(value))
        elif name == "confidence":
            value = round(float(value), 3)
        elif name == "top_features":
            value = [feature_entry(f, i) for i, f in enumerate(alert.top_features, 1)]
        elif name == "context_text":
            value = sanitise_untrusted(value, redact=pseudo.redact)
        payload[name] = value
        if name == "dst_port" and alert.dst_port in SERVICES:
            payload["dst_service"] = SERVICES[alert.dst_port]
        if name == "family":
            payload["family_description"] = FAMILY_DESCRIPTION.get(str(value), str(value))
    return payload


def payload_features(payload: dict[str, Any]) -> dict[str, float]:
    return {f["name"]: float(f["value"]) for f in payload.get("top_features", [])}
