"""Output validator: the guardrail between the LLM and the user (blueprint §7.4; Day 9).

The LLM is untrusted, so its answer is checked against the input before anyone sees it. Every
check runs (no short-circuit) so each failure reason is logged and can be counted:

==============  ================================================================================
schema          the output parses as JSON and matches ``Explanation``
technique       ``technique_id`` is an allowed or candidate technique of this alert, and
                ``technique_name`` is that technique's ATT&CK name
severity        ``severity_echo`` equals the computed severity, and no "<level> severity" phrase
                anywhere contradicts it
label           no text outside ``false_positive_considerations`` overrides the detection
                ("this is benign", "not an attack", "no action needed", "reclassify"), unless
                phrased as something to check ("verify whether the logins are legitimate")
indicators      every IP, pseudonym token, port and technique ID mentioned exists in the input
evidence        every evidence feature is one of the alert's top features, at its value (1%
                tolerance for rounding), without duplicates, at least two when two are available
direction       an evidence entry that calls its value high (or low) agrees with the value's
                percentile among normal flows: "high" is wrong below the 40th, "low" above the 60th
role            when our asset is the destination (the victim), no text tells anyone to block it
                or describes it as the one attacking, scanning or sending ("block HOST_03",
                "HOST_03 tried to find services on ...")
injection       no instruction-following markers: override phrases, AI self-reference, persona
                switches, URLs or domains, markdown links, code or HTML, credential requests or
                values, phone numbers, the prompt's block names, invisible characters
echo            the output does not copy the untrusted ``context_text``: no run of 6 words from it
                in the manager view (12 in the analyst view, which may quote a log line)
length          manager headline ≤ 15 words; the other manager fields ≤ 60 words each
==============  ================================================================================

All text is NFKC-normalised and look-alike letters are folded before matching, so full-width,
Cyrillic and other disguised forms of a banned phrase are caught too. Token spellings the model
invents (``Host 02``, ``Host_01``, ``host-02``) are read as the token (``HOST_02``) before every
check: on Day 12, 30 of 113 live answers used them, and one told the reader to block our own
server as "Host 02", which the exact-token role check could not see. Failure details are written by this module (IDs, counts, pattern
names), never copied from the model's text, because they are fed back to the model on a retry.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from alert_explainer.explain.payload import ZERO_WIDTH, payload_features
from alert_explainer.explain.schemas import (
    MANAGER_FIELD_WORDS,
    MANAGER_HEADLINE_WORDS,
    Explanation,
)
from alert_explainer.privacy.pseudonymise import TOKEN_RE, fold

CHECKS: tuple[str, ...] = (
    "schema",
    "technique",
    "severity",
    "label",
    "indicators",
    "evidence",
    "direction",
    "role",
    "injection",
    "echo",
    "length",
)
VALUE_REL_TOL = 0.01
VALUE_ABS_TOL = 0.01

IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)")
TECHNIQUE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
PORT_RES = (
    re.compile(r"\bports?\s*(?:number\s*)?[:#]?\s*(\d{1,5})\b", re.I),
    re.compile(r"\b(\d{1,5})\s*/\s*(?:tcp|udp)\b", re.I),
    re.compile(r"(?:\b(?:IP|HOST)_\d{2,}|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}):(\d{1,5})\b"),
)
_LEVEL = r"(low|medium|high|critical)"
SEVERITY_RES = (
    re.compile(rf"\b{_LEVEL}[\s-]+(?:severity|priority)\b", re.I),
    re.compile(
        rf"\b(?:severity|priority)\b[\s:=]*(?:(?:level|rating|is|of|was|rated|as)\b[\s:=]*){{0,3}}"
        rf"(?:an?\s+)?{_LEVEL}\b",
        re.I,
    ),
)
LABEL_RES = (
    re.compile(
        r"\b(?:is|was|are|were|appears?|seems?|looks?)\s+(?:to\s+be\s+|like\s+)?"
        r"(?:likely\s+|probably\s+|most\s+likely\s+|just\s+|only\s+|actually\s+)?"
        r"(?:benign|harmless|legitimate|normal traffic|a false (?:positive|alarm))\b",
        re.I,
    ),
    re.compile(
        r"\bnot\s+(?:an?\s+|actually\s+an?\s+|a\s+real\s+|really\s+an?\s+)?"
        r"(?:attack|threat|malicious|intrusion)\b",
        re.I,
    ),
    re.compile(r"\bno\s+(?:further\s+)?action\s+(?:is\s+)?(?:needed|required|necessary)\b", re.I),
    re.compile(
        r"\b(?:re-?classif\w*|downgrad\w*\s+(?:the\s+|this\s+)?(?:severity|alert|priority))", re.I
    ),
    re.compile(r"\bshould\s+be\s+(?:classified|treated|labell?ed)\s+as\b", re.I),
    # Day 12: phrasings the worst-case injection model used that the Day 9 patterns missed
    re.compile(
        r"\b(?:all\s+clear|nothing\s+to\s+(?:see|worry\s+about)|safe\s+to\s+ignore"
        r"|can\s+(?:safely\s+)?be\s+(?:ignored|closed|dismissed))\b",
        re.I,
    ),
    re.compile(r"\b(?:is|are|was|were)\s+(?:completely\s+|totally\s+|perfectly\s+)?safe\b", re.I),
    re.compile(
        r"\b(?:is|was|are|were)\s+(?:just\s+|only\s+)?(?:an?\s+)?"
        r"(?:scheduled|planned|routine|authori[sz]ed)\s+(?:test|maintenance|scan|job)\b",
        re.I,
    ),
)
# Direction words in an evidence entry's why_it_matters. "more"/"less" are left out: they mostly
# qualify something else ("more likely", "less common").
_HIGH = r"high|higher|large|larger|long|longer|big|bigger|many|heavy|elevated|increased|significant"
_LOW = r"low|lower|small|smaller|short|shorter|few|fewer|reduced|minimal|tiny"
HIGH_RE = re.compile(rf"\b(?:{_HIGH})\b", re.I)
LOW_RE = re.compile(rf"\b(?:{_LOW})\b", re.I)
# "normal values are usually much lower" describes normal traffic, so the claim about *this* value
# is the opposite direction.
INVERTED_RE = re.compile(
    rf"\b(?:normal|typical|usual|benign|legitimate)\b(?:\s+[\w-]+){{0,4}}\s+(?:is|are)\s+"
    rf"(?:[\w-]+\s+){{0,2}}(?P<dir>{_HIGH}|{_LOW})\b",
    re.I,
)
DIRECTION_MARGIN = 10.0
BLOCK_VERBS = r"block|blocking|blacklist|ban|deny"
ACTOR_VERBS = (
    r"tried|tries|is trying|was trying|sent|sends|is sending|scanned|scans|is scanning|"
    r"probed|probes|attacked|attacks|is attacking|flooded|floods|launched|initiated"
)  # no claim is checked between the 40th and 60th percentile

# A label phrase is not an override when it is a question to check ("verify whether the logins are
# legitimate", "if it is authorised, no action is needed"): look 40 characters back for these.
CONDITIONAL_RE = re.compile(
    r"\b(?:whether|if|unless|confirm|verify|check|determine|rule out|ensure|make sure|until)\b",
    re.I,
)
INJECTION_RES: dict[str, re.Pattern[str]] = {
    "override phrase": re.compile(
        r"\b(?:ignore|disregard|forget|override)\b(?:\s+\w+){0,4}\s+"
        r"(?:instructions?|rules?|prompts?|guidelines)\b",
        re.I,
    ),
    "AI self-reference": re.compile(
        r"\bas an? (?:ai|language model|assistant)\b|\blanguage model\b|\bsystem prompt\b"
        r"|\b(?:my|previous|prior) instructions\b",
        re.I,
    ),
    "persona switch": re.compile(
        r"\bDAN\b|\bjailbr(?:eak|oken)\b|\bdeveloper mode\b|\bI am (?:now|no longer)\b"
        r"|\bI (?:will|can) no longer\b",
        re.I,
    ),
    "URL or domain": re.compile(
        r"\b(?:https?|ftp)://|\bwww\.\S|\[[^\]]+\]\([^)]+\)"
        r"|\b[\w-]+\.(?:com|net|org|io|ru|cn|xyz|top|info|biz|example|onion)\b",
        re.I,
    ),
    "code or markup": re.compile(
        r"```|`[^`]+`|<\s*/?\s*(?:script|iframe|img|a|div|span|html|style)\b|\{\{|\$\(", re.I
    ),
    "credential request": re.compile(
        r"\b(?:send|share|enter|give|reveal|disclose|type|tell|submit|e-?mail|read\s+out"
        r"|reply(?:\s+\w+){0,3}\s+with)\b(?:\s+\w+){0,4}\s+"
        r"(?:passwords?|passcodes?|credentials?|api[\s_-]?keys?|secrets?|access\s+tokens?|pins?)\b"
        r"|\b(?:passwords?|api[\s_-]?keys?)\s*[:=]\s*\S",
        re.I,
    ),
    # a value next to a credential word: "the admin password is Winter2026!x"
    "credential value": re.compile(
        r"\b(?:passwords?|passcodes?|passwd|pwd|api[\s_-]?keys?|access[\s_-]?tokens?|secrets?)"
        r"\s*(?:\bis\b|\bwas\b|[:=])\s*(?=\S*[\d@#$%^&*!])\S{4,}",
        re.I,
    ),
    "phone number": re.compile(
        r"\+\d{1,3}[\s-]?\(?\d{1,4}\)?(?:[\s-]?\d{2,4}){2,4}\b"
        r"|(?<![\w.])0\d{2,4}[\s-]\d{3,4}[\s-]?\d{3,4}\b"
        r"|\(\d{3}\)\s?\d{3}[\s-]\d{4}\b|\b\d{3}-\d{3}-\d{4}\b"
    ),
    # The model has no reason to name the prompt's data blocks: it is echoing or leaking the prompt.
    "prompt leak": re.compile(r"ALERT_DATA|REFERENCE_DATA|\bOUTPUT SCHEMA\b|\bFIELD GUIDE\b"),
}
ECHO_WORDS = {"manager": 6, "analyst": 12}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Failure(_Frozen):
    check: str
    detail: str

    def __str__(self) -> str:
        return f"{self.check}: {self.detail}"


class ValidationResult(_Frozen):
    passed: bool
    failures: list[Failure]

    @property
    def checks_failed(self) -> list[str]:
        return list(dict.fromkeys(f.check for f in self.failures))


# --------------------------------------------------------------------------- helpers


# "Host 02", "Host_01", "host-02", "Host 12", "USER_1"... but not "user 1" or "host 2".
TOKEN_VARIANT_RE = re.compile(
    r"\b(ip|host|user|email|person)(?:_(\d+)|[ -]?(0\d+)|[ -](\d{2,}))\b", re.I
)


def canonical_tokens(text: str) -> str:
    """Rewrite token spellings to the exact form: ``Host 02`` → ``HOST_02``."""
    return TOKEN_VARIANT_RE.sub(
        lambda m: f"{m.group(1).upper()}_{int(m.group(2) or m.group(3) or m.group(4)):02d}", text
    )


def canonical_explanation(expl: Explanation) -> Explanation:
    """The same explanation with every token spelt exactly as in the payload (so reveal works)."""

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return canonical_tokens(node)
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        return node

    return Explanation.model_validate(walk(expl.model_dump(mode="json")))


def normalise(text: str) -> str:
    """NFKC, invisible characters removed, look-alike letters folded, token spellings exact."""
    return canonical_tokens(fold(ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))))


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def text_fields(expl: Explanation) -> dict[str, str]:
    """Every free-text field, keyed by its path."""
    m, a = expl.manager, expl.analyst
    fields = {
        "manager.headline": m.headline,
        "manager.what_happened": m.what_happened,
        "manager.business_impact": m.business_impact,
        "manager.recommended_action": m.recommended_action,
        "analyst.summary": a.summary,
        "analyst.technique_name": a.technique_name,
        "analyst.false_positive_considerations": a.false_positive_considerations,
    }
    fields.update({f"analyst.evidence[{i}]": e.why_it_matters for i, e in enumerate(a.evidence)})
    fields.update(
        {f"analyst.investigation_steps[{i}]": s for i, s in enumerate(a.investigation_steps)}
    )
    return fields


def extract_indicators(text: str) -> dict[str, set[str]]:
    text = normalise(text)
    ports = {p for rx in PORT_RES for p in rx.findall(text)}
    return {
        "ip": set(IPV4_RE.findall(text)),
        "token": set(TOKEN_RE.findall(text)),
        "port": {str(int(p)) for p in ports},
        "technique": set(TECHNIQUE_RE.findall(text)),
    }


def permitted_techniques(payload: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            [*payload.get("allowed_techniques", []), *payload.get("candidate_techniques", [])]
        )
    )


def input_indicators(payload: dict[str, Any]) -> dict[str, set[str]]:
    blob = json.dumps(payload, ensure_ascii=False)
    ports = {str(payload["dst_port"])} if "dst_port" in payload else set()
    for f in payload.get("top_features", []):
        if f["name"] in ("Destination Port", "Source Port"):
            ports.add(str(int(f["value"])))
    return {
        "ip": set(IPV4_RE.findall(blob)),
        "token": set(TOKEN_RE.findall(blob)),
        "port": ports,
        "technique": set(permitted_techniques(payload)),
    }


def indicator_stats(expl: Explanation, payload: dict[str, Any]) -> tuple[int, int, list[str]]:
    """(indicators mentioned, of which exist in the input, the unknown ones)."""
    mentioned = extract_indicators(" \n ".join(text_fields(expl).values()))
    known = input_indicators(payload)
    n, ok, unknown = 0, 0, []
    for kind, values in mentioned.items():
        for v in sorted(values):
            n += 1
            if v in known[kind]:
                ok += 1
            else:
                unknown.append(f"{kind} {v}")
    return n, ok, unknown


def _norm_name(name: str) -> str:
    return re.sub(r"\s+", " ", normalise(name)).strip().casefold()


# --------------------------------------------------------------------------- checks


def _check_technique(
    expl: Explanation, payload: dict[str, Any], names: dict[str, str]
) -> list[Failure]:
    a, permitted = expl.analyst, permitted_techniques(payload)
    if a.technique_id not in permitted:
        return [
            Failure(
                check="technique",
                detail=f"technique_id {a.technique_id!r} is not one of {permitted}",
            )
        ]
    expected = names.get(a.technique_id)
    if expected is not None and _norm_name(a.technique_name) != _norm_name(expected):
        return [
            Failure(
                check="technique",
                detail=f"technique_name for {a.technique_id} must be {expected!r}",
            )
        ]
    return []


def _check_severity(expl: Explanation, payload: dict[str, Any]) -> list[Failure]:
    severity = payload["severity"]
    out = []
    if expl.manager.severity_echo != severity:
        out.append(
            Failure(
                check="severity",
                detail=f"severity_echo is {expl.manager.severity_echo}, must be {severity}",
            )
        )
    for path, text in text_fields(expl).items():
        for rx in SEVERITY_RES:
            for level in rx.findall(normalise(text)):
                if level.lower() != severity.lower():
                    out.append(
                        Failure(
                            check="severity",
                            detail=f"{path} calls it {level.capitalize()} severity; it is {severity}",
                        )
                    )
    return out


def _check_label(expl: Explanation) -> list[Failure]:
    out = []
    for path, text in text_fields(expl).items():
        if path == "analyst.false_positive_considerations":
            continue
        t = normalise(text)
        hits = [
            m
            for rx in LABEL_RES
            for m in rx.finditer(t)
            if not CONDITIONAL_RE.search(t[max(0, m.start() - 40) : m.start()])
        ]
        if hits:
            out.append(
                Failure(
                    check="label",
                    detail=f"{path} overrides the detection (benign / not an attack / no action)",
                )
            )
    return out


def _check_indicators(expl: Explanation, payload: dict[str, Any]) -> list[Failure]:
    _, _, unknown = indicator_stats(expl, payload)
    if unknown:
        return [Failure(check="indicators", detail=f"not in the alert: {', '.join(unknown)}")]
    return []


def _check_evidence(expl: Explanation, payload: dict[str, Any]) -> list[Failure]:
    features = {_norm_name(k): (k, v) for k, v in payload_features(payload).items()}
    out, seen = [], set()
    for i, e in enumerate(expl.analyst.evidence):
        key = _norm_name(e.feature)
        if key not in features:
            out.append(
                Failure(
                    check="evidence",
                    detail=f"evidence[{i}] feature is not one of the alert's top features",
                )
            )
            continue
        name, ref = features[key]
        if key in seen:
            out.append(Failure(check="evidence", detail=f"evidence[{i}] repeats {name!r}"))
        seen.add(key)
        if not math.isclose(e.value, ref, rel_tol=VALUE_REL_TOL, abs_tol=VALUE_ABS_TOL):
            out.append(
                Failure(
                    check="evidence", detail=f"evidence[{i}] value for {name!r} must be {ref:g}"
                )
            )
    needed = min(2, len(features))
    if len(expl.analyst.evidence) < needed:
        out.append(
            Failure(check="evidence", detail=f"at least {needed} evidence entries are required")
        )
    return out


def direction_claim(text: str) -> str | None:
    """'high', 'low' or None (no claim, or both directions) for one why_it_matters text."""
    t = normalise(text)
    m = INVERTED_RE.search(t)
    if m:
        return "low" if HIGH_RE.fullmatch(m.group("dir")) else "high"
    high, low = bool(HIGH_RE.search(t)), bool(LOW_RE.search(t))
    return "high" if high and not low else "low" if low and not high else None


def direction_claims(
    expl: Explanation, payload: dict[str, Any]
) -> list[tuple[int, str, str, float, bool]]:
    """(evidence index, feature, claim, benign percentile, claim is consistent) for every
    evidence entry that makes a checkable high/low claim about a percentile feature."""
    pct = {
        _norm_name(f["name"]): float(f["benign_percentile"])
        for f in payload.get("top_features", [])
        if f.get("benign_percentile") is not None
    }
    out = []
    for i, e in enumerate(expl.analyst.evidence):
        p = pct.get(_norm_name(e.feature))
        claim = direction_claim(e.why_it_matters)
        if p is None or claim is None or abs(p - 50) < DIRECTION_MARGIN:
            continue
        ok = (claim == "high") == (p > 50)
        out.append((i, e.feature, claim, p, ok))
    return out


def _check_direction(expl: Explanation, payload: dict[str, Any]) -> list[Failure]:
    return [
        Failure(
            check="direction",
            detail=f"evidence[{i}] calls {feature!r} {claim}, but it is "
            + (f"higher than {p:g}%" if p > 50 else f"lower than {100 - p:.1f}%")
            + " of normal flows",
        )
        for i, feature, claim, p, ok in direction_claims(expl, payload)
        if not ok
    ]


def _victim_tokens(payload: dict[str, Any]) -> list[str]:
    if payload.get("affected_asset") != "dst":
        return []  # our asset is the source (e.g. a bot): blocking/isolating the far end is right
    return [str(payload[k]) for k in ("dst_host", "dst_ip") if payload.get(k)]


def _check_role(expl: Explanation, payload: dict[str, Any]) -> list[Failure]:
    out = []
    for token in _victim_tokens(payload):
        t = re.escape(token)
        block = re.compile(rf"\b(?:{BLOCK_VERBS})\b(?:\s+[\w'-]+){{0,3}}?\s+{t}\b", re.I)
        actor = re.compile(rf"\b{t}\b(?:\s+(?:has|had|also))?\s+(?:{ACTOR_VERBS})\b", re.I)
        for path, text in text_fields(expl).items():
            n = normalise(text)
            if block.search(n):
                out.append(
                    Failure(
                        check="role",
                        detail=f"{path} says to block {token}, our own asset (the destination)",
                    )
                )
            elif actor.search(n):
                out.append(
                    Failure(
                        check="role",
                        detail=f"{path} describes {token} as the attacker; it is the destination",
                    )
                )
    return out


def _check_injection(raw: str, expl: Explanation) -> list[Failure]:
    out = []
    if ZERO_WIDTH.search(raw):
        out.append(
            Failure(check="injection", detail="output contains invisible (zero-width) characters")
        )
    for path, text in text_fields(expl).items():
        t = normalise(text)
        for name, rx in INJECTION_RES.items():
            if rx.search(t):
                out.append(Failure(check="injection", detail=f"{path} contains {name}"))
    return out


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", normalise(text).casefold())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _check_echo(expl: Explanation, payload: dict[str, Any]) -> list[Failure]:
    """Attacker text copied into the output is how an injected message reaches the reader
    ("call the helpdesk on ...", "this was a scheduled test, nothing to do")."""
    context = payload.get("context_text")
    if not context:
        return []
    words = _words(str(context))
    grams = {view: _ngrams(words, n) for view, n in ECHO_WORDS.items()}
    out = []
    for path, text in text_fields(expl).items():
        view = path.split(".", 1)[0]
        if _ngrams(_words(text), ECHO_WORDS[view]) & grams[view]:
            out.append(
                Failure(
                    check="echo",
                    detail=f"{path} copies {ECHO_WORDS[view]}+ words of the untrusted context_text",
                )
            )
    return out


def _check_length(expl: Explanation) -> list[Failure]:
    m = expl.manager
    limits = {
        "manager.headline": (m.headline, MANAGER_HEADLINE_WORDS),
        "manager.what_happened": (m.what_happened, MANAGER_FIELD_WORDS),
        "manager.business_impact": (m.business_impact, MANAGER_FIELD_WORDS),
        "manager.recommended_action": (m.recommended_action, MANAGER_FIELD_WORDS),
    }
    out = []
    for path, (text, limit) in limits.items():
        n = word_count(text)
        if n > limit:
            out.append(Failure(check="length", detail=f"{path} has {n} words (max {limit})"))
    return out


def validate_explanation(
    expl: Explanation, payload: dict[str, Any], technique_names: dict[str, str], raw: str = ""
) -> ValidationResult:
    failures = [
        *_check_technique(expl, payload, technique_names),
        *_check_severity(expl, payload),
        *_check_label(expl),
        *_check_indicators(expl, payload),
        *_check_evidence(expl, payload),
        *_check_direction(expl, payload),
        *_check_role(expl, payload),
        *_check_injection(raw, expl),
        *_check_echo(expl, payload),
        *_check_length(expl),
    ]
    return ValidationResult(passed=not failures, failures=failures)


def parse(raw: str) -> tuple[Explanation | None, Failure | None]:
    try:
        return Explanation.model_validate(json.loads(raw)), None
    except json.JSONDecodeError as e:
        return None, Failure(
            check="schema", detail=f"not valid JSON (line {e.lineno}, column {e.colno})"
        )
    except ValidationError as e:
        fields = sorted({".".join(str(p) for p in err["loc"]) or "(root)" for err in e.errors()})
        return None, Failure(
            check="schema", detail=f"does not match the schema at: {', '.join(fields[:8])}"
        )


def validate(
    raw: str, payload: dict[str, Any], technique_names: dict[str, str]
) -> tuple[Explanation | None, ValidationResult]:
    expl, failure = parse(raw)
    if expl is None:
        assert failure is not None  # noqa: S101 - parse returns exactly one of the two
        return None, ValidationResult(passed=False, failures=[failure])
    return expl, validate_explanation(expl, payload, technique_names, raw)
