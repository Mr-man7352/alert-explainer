"""Pseudonymise identifiers before the LLM sees them (blueprint §8; Days 8 and 10).

Two parts:

``TokenMap``
    Stable value → token map (``192.168.10.50 → IP_02``). The same real value always gets the
    same token, so explanations of related alerts stay coherent and the validator can check that
    every token in an answer was in the input. In memory by default; with a ``TokenStore`` (the
    Fernet-encrypted ``Vault``) tokens persist across runs and can be revealed by an analyst.
    ``token()`` is idempotent: a value that already *is* a token of that type is returned as is,
    so an alert stored pseudonymised can be pseudonymised again without renumbering.

``Pseudonymiser``
    Redacts **free text** (``context_text``: user-agents, log notes, anything an attacker can
    write) in two passes:

    1. **Presidio** (``backend="presidio"``): the built-in IP recogniser, an e-mail pattern,
       spaCy NER for person names, and exact-match deny-lists built from the asset inventory for
       hostnames, usernames, full names and e-mails. Deny-lists are used for the inventory because
       NER is unreliable on hostnames like ``fin-ws-003`` (blueprint §17).
    2. A **deterministic safety net**, always run: lenient IPv4 (leading zeros allowed, so
       ``192.168.010.050`` is caught), IPv6, e-mail and the same inventory deny-lists, as plain
       regular expressions. Anything it still finds after Presidio is counted in
       ``RedactionStats.safety_net`` so a Presidio miss is measured rather than silent.

    Text is folded before matching: Unicode NFKC (full-width ``１９２`` → ``192``) and a small
    table of Cyrillic/Greek look-alike letters (``wеb-01`` with a Cyrillic ``е`` → ``web-01``).
    The folding is one character to one character, so it is applied to the whole text.

Inventory full names map to the owner's ``USER`` token, so "Jane Smith" and ``j.smith`` are the
same person in an explanation. Unknown person names found by NER get ``PERSON`` tokens.

Limits (stated in the DPIA): an identifier glued to other word characters (``xweb-01``) is not a
match, by design, to avoid redacting parts of ordinary words; NER can miss unusual names.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

if TYPE_CHECKING:
    from alert_explainer.data.inventory import Inventory

Entity = Literal["ip", "host", "user", "email", "person"]
ENTITY_PREFIX: dict[str, str] = {
    "ip": "IP",
    "host": "HOST",
    "user": "USER",
    "email": "EMAIL",
    "person": "PERSON",
}
PREFIX_ENTITY: dict[str, str] = {v: k for k, v in ENTITY_PREFIX.items()}
FIELD_ENTITY: dict[str, Entity] = {
    "src_ip": "ip",
    "dst_ip": "ip",
    "src_host": "host",
    "dst_host": "host",
    "src_owner": "user",
    "dst_owner": "user",
}
TOKEN_RE = re.compile(r"\b(?:IP|HOST|USER|EMAIL|PERSON)_\d{2,}\b")
_EXACT_TOKEN = re.compile(r"^(IP|HOST|USER|EMAIL|PERSON)_(\d{2,})$")

# Cyrillic and Greek letters that look like Latin ones (a subset of Unicode's confusables).
CONFUSABLES = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
        "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "ԛ": "q", "ԝ": "w",
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
        "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
        "α": "a", "ο": "o", "ν": "v", "ι": "i", "κ": "k", "ρ": "p", "τ": "t", "υ": "u",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
        "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    }
)  # fmt: skip


def fold(text: str) -> str:
    """NFKC + look-alike folding. Used before any matching on untrusted text."""
    return unicodedata.normalize("NFKC", text).translate(CONFUSABLES)


def parse_ipv4(text: str) -> str | None:
    """Canonical dotted quad, accepting leading zeros (``010`` → ``10``); None if not an IPv4."""
    parts = text.split(".")
    if len(parts) != 4 or not all(p.isdigit() and len(p) <= 3 for p in parts):
        return None
    octets = [int(p) for p in parts]
    if any(o > 255 for o in octets):
        return None
    return ".".join(str(o) for o in octets)


def parse_ipv6(text: str) -> str | None:
    import ipaddress

    if text.count(":") < 2 or not re.search(r"[0-9A-Fa-f]", text):
        return None
    try:
        addr = ipaddress.IPv6Address(text)
    except ValueError:
        return None
    # ::ffff:192.168.10.50 is the IPv4 host itself: same token as 192.168.10.50
    return str(addr.ipv4_mapped) if addr.ipv4_mapped is not None else str(addr)


def canonical(entity: str, value: str) -> str:
    """The form a value is stored and compared in (so ``WEB-01`` and ``web-01`` are one host)."""
    value = " ".join(fold(str(value)).split())
    if entity == "ip":
        return parse_ipv4(value) or parse_ipv6(value) or value
    if entity == "person":
        return value.casefold()
    return value.lower()


def is_token(value: str, entity: str | None = None) -> bool:
    m = _EXACT_TOKEN.match(value)
    if m is None:
        return False
    return entity is None or PREFIX_ENTITY[m.group(1)] == entity


class TokenStore(Protocol):
    """Persistent token allocation (implemented by ``privacy.vault.Vault``)."""

    def get_or_create(self, entity: str, value: str) -> str: ...

    def reveal(self, token: str) -> str | None: ...


class TokenMap:
    """Stable value → token map, numbered in order of first appearance per entity type."""

    def __init__(self, store: TokenStore | None = None) -> None:
        self.store = store
        self._forward: dict[tuple[str, str], str] = {}
        self._reverse: dict[str, str] = {}
        self._counts: Counter[str] = Counter()

    def token(self, entity: Entity | str, value: str) -> str:
        value = str(value)
        if is_token(value, entity):
            return value
        key = (entity, canonical(entity, value))
        if self.store is not None:
            # Always ask the store: after retention shreds an entry, the value gets a new token
            # here too, not a stale one from memory.
            tok = self.store.get_or_create(*key)
        elif key in self._forward:
            return self._forward[key]
        else:
            self._counts[entity] += 1
            tok = f"{ENTITY_PREFIX[entity]}_{self._counts[entity]:02d}"
        self._forward[key] = tok
        self._reverse[tok] = key[1]
        return tok

    def reveal(self, token: str) -> str | None:
        """The real value behind a token: from the store if there is one (so a shredded value
        cannot be revealed from memory), else from this map."""
        if self.store is not None:
            return self.store.reveal(token)
        return self._reverse.get(token)

    def known(self) -> list[tuple[str, str]]:
        """(entity, canonical value) pairs tokenised so far in this process."""
        return list(self._forward)

    def real_values(self) -> set[str]:
        """Every real value tokenised so far (for leak tests: none may reach the LLM)."""
        return {value for _, value in self._forward}

    def __len__(self) -> int:
        return len(self._forward)


# --------------------------------------------------------------------------- free text

IPV4_CANDIDATE = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d])")
IPV6_CANDIDATE = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])")
EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)
WORD_BEFORE = r"(?<![A-Za-z0-9_.\-])"
WORD_AFTER = r"(?![A-Za-z0-9_\-])"


@dataclass
class RedactionStats:
    """Counts per entity type, and how many of them only the safety net caught."""

    by_entity: Counter[str] = field(default_factory=Counter)
    safety_net: Counter[str] = field(default_factory=Counter)
    texts: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "texts": self.texts,
            "redacted_by_entity": dict(self.by_entity),
            "caught_only_by_safety_net": dict(self.safety_net),
        }


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    entity: str  # one of ENTITY_PREFIX
    value: str  # the value to tokenise (canonicalised by TokenMap)


def _replace(text: str, spans: Iterable[Span], token: Callable[[str, str], str]) -> str:
    """Replace non-overlapping spans (earlier and longer spans win) with their tokens."""
    chosen: list[Span] = []
    for s in sorted(spans, key=lambda s: (s.start, -(s.end - s.start))):
        if chosen and s.start < chosen[-1].end:
            continue
        chosen.append(s)
    out, pos = [], 0
    for s in chosen:
        out.append(text[pos : s.start])
        out.append(token(s.entity, s.value))
        pos = s.end
    out.append(text[pos:])
    return "".join(out)


class InventoryTerms:
    """Exact-match deny-lists: term (lower case) → (entity, value).

    Built from the inventory (hostnames, usernames, full names, e-mails) and, in addition, from
    every non-IP value already tokenised from an alert's structured fields: a hostname that is in
    ``dst_host`` is redacted from that alert's free text even without an inventory.
    """

    def __init__(self, inventory: Inventory | None, known: Iterable[tuple[str, str]] = ()) -> None:
        self.terms: dict[str, tuple[str, str]] = {}
        for entity, value in known:
            if entity != "ip" and len(value) >= 3:
                self.terms[" ".join(value.lower().split())] = (entity, value)
        if inventory is None:
            return
        for a in inventory.assets.values():
            self.terms[a.owner_email.lower()] = ("email", a.owner_email)
            self.terms[a.hostname.lower()] = ("host", a.hostname)
            self.terms[a.owner_username.lower()] = ("user", a.owner_username)
            self.terms[" ".join(a.owner_name.lower().split())] = ("user", a.owner_username)

    @cached_property
    def pattern(self) -> re.Pattern[str] | None:
        if not self.terms:
            return None
        alts = sorted(self.terms, key=len, reverse=True)  # longest first: emails before usernames
        body = "|".join(r"\s+".join(re.escape(w) for w in t.split()) for t in alts)
        return re.compile(f"{WORD_BEFORE}(?:{body}){WORD_AFTER}", re.IGNORECASE)

    def lookup(self, matched: str) -> tuple[str, str]:
        return self.terms[" ".join(matched.lower().split())]


def regex_spans(text: str, terms: InventoryTerms) -> list[Span]:
    """Deterministic detection: inventory terms, e-mails, IPv6, lenient IPv4. Skips tokens."""
    spans: list[Span] = []
    taken = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    def add(a: int, b: int, entity: str, value: str) -> None:
        if free(a, b):
            spans.append(Span(a, b, entity, value))
            taken.append((a, b))

    for m in EMAIL_RE.finditer(text):
        add(m.start(), m.end(), "email", m.group())
    if terms.pattern is not None:
        for m in terms.pattern.finditer(text):
            entity, value = terms.lookup(m.group())
            add(m.start(), m.end(), entity, value)
    for m in IPV6_CANDIDATE.finditer(text):
        if (v6 := parse_ipv6(m.group())) is not None:
            add(m.start(), m.end(), "ip", v6)
    for m in IPV4_CANDIDATE.finditer(text):
        if (v4 := parse_ipv4(m.group())) is not None:
            add(m.start(), m.end(), "ip", v4)
    return spans


class Pseudonymiser:
    """Structured fields and free text → tokens, sharing one ``TokenMap``."""

    def __init__(
        self,
        tokens: TokenMap | None = None,
        inventory: Inventory | None = None,
        backend: Literal["presidio", "regex"] = "presidio",
        detect_person_names: bool = True,
    ) -> None:
        self.tokens = tokens if tokens is not None else TokenMap()
        self.inventory = inventory
        self.terms = InventoryTerms(inventory)  # what Presidio's deny-list recogniser uses
        self._known_terms: tuple[int, InventoryTerms] = (-1, self.terms)
        self.backend = backend
        self.detect_person_names = detect_person_names
        self.stats = RedactionStats()
        self._presidio: PresidioDetector | None = None

    def token(self, entity: Entity | str, value: str) -> str:
        return self.tokens.token(entity, value)

    @property
    def presidio(self) -> PresidioDetector:
        if self._presidio is None:
            self._presidio = PresidioDetector(self.terms, self.detect_person_names)
        return self._presidio

    def regex_terms(self) -> InventoryTerms:
        """Inventory terms plus the values tokenised so far (rebuilt when that set grows)."""
        size = len(self.tokens)
        if self._known_terms[0] != size:
            self._known_terms = (size, InventoryTerms(self.inventory, self.tokens.known()))
        return self._known_terms[1]

    def redact(self, text: str) -> str:
        """Free text with every detected identifier replaced by its token."""
        if not text:
            return text
        self.stats.texts += 1
        text = fold(text)
        counted = self._counting_token(self.stats.by_entity)
        if self.backend == "presidio":
            text = _replace(text, self.presidio.spans(text), counted)
            net = Counter[str]()
            spans = regex_spans(text, self.regex_terms())
            text = _replace(text, spans, self._counting_token(net, counted))
            self.stats.safety_net.update(net)
        else:
            text = _replace(text, regex_spans(text, self.regex_terms()), counted)
        return text

    def _counting_token(
        self, counter: Counter[str], inner: Callable[[str, str], str] | None = None
    ) -> Callable[[str, str], str]:
        def tok(entity: str, value: str) -> str:
            counter[entity] += 1
            return inner(entity, value) if inner else self.tokens.token(entity, value)

        return tok


SPACY_LABELS_IGNORED = (
    "CARDINAL", "DATE", "EVENT", "FAC", "GPE", "LANGUAGE", "LAW", "LOC", "MONEY", "NORP",
    "ORDINAL", "ORG", "PERCENT", "PRODUCT", "QUANTITY", "TIME", "WORK_OF_ART",
)  # fmt: skip


class PresidioDetector:
    """Presidio ``AnalyzerEngine`` with only the recognisers this project needs.

    The predefined registry is not loaded: several of its recognisers (credit cards, phone
    numbers…) are irrelevant here, and its e-mail recogniser validates domains with
    ``tldextract``, which tries to download the public-suffix list at runtime and rejects the
    reserved ``corp.example`` domain the synthetic inventory uses.
    """

    ENTITY_MAP: ClassVar[dict[str, str]] = {
        "IP_ADDRESS": "ip",
        "EMAIL_ADDRESS": "email",
        "PERSON": "person",
        "INVENTORY": "inventory",
    }

    def __init__(self, terms: InventoryTerms, detect_person_names: bool = True) -> None:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_analyzer.predefined_recognizers import IpRecognizer, SpacyRecognizer

        self.terms = terms
        nlp = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
                "ner_model_configuration": {
                    "model_to_presidio_entity_mapping": {"PERSON": "PERSON", "PER": "PERSON"},
                    "labels_to_ignore": list(SPACY_LABELS_IGNORED),
                    "low_score_entity_names": [],
                },
            }
        ).create_engine()
        registry = RecognizerRegistry(supported_languages=["en"])
        registry.add_recognizer(IpRecognizer())
        registry.add_recognizer(
            PatternRecognizer(
                supported_entity="EMAIL_ADDRESS",
                patterns=[Pattern("email", EMAIL_RE.pattern, 0.9)],
                name="EmailPattern",
            )
        )
        if terms.pattern is not None:
            registry.add_recognizer(
                PatternRecognizer(
                    supported_entity="INVENTORY",
                    patterns=[Pattern("inventory", terms.pattern.pattern, 1.0)],
                    name="InventoryDenyList",
                    global_regex_flags=re.IGNORECASE | re.MULTILINE,
                )
            )
        self.entities = ["IP_ADDRESS", "EMAIL_ADDRESS"] + (["INVENTORY"] if terms.terms else [])
        if detect_person_names:
            registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON"]))
            self.entities.append("PERSON")
        self.engine = AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=["en"])

    def spans(self, text: str) -> list[Span]:
        results = self.engine.analyze(
            text=text, language="en", entities=self.entities, score_threshold=0.5
        )
        token_spans = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
        out: list[Span] = []
        for r in results:
            if any(r.start < e and r.end > s for s, e in token_spans):
                continue  # already a token (idempotence): NER likes to call USER_03 a person
            matched = text[r.start : r.end]
            kind = self.ENTITY_MAP[r.entity_type]
            if kind == "inventory":
                entity, value = self.terms.lookup(matched)
            elif kind == "person":
                key = " ".join(matched.lower().split())
                # an inventory name NER also found maps to that user; anyone else is a PERSON
                entity, value = self.terms.terms.get(key, ("person", matched))
            elif kind == "ip":
                value = parse_ipv4(matched) or parse_ipv6(matched) or ""
                if not value:
                    continue
                entity = "ip"
            else:
                entity, value = kind, matched
            out.append(Span(r.start, r.end, entity, value))
        return out


def reveal_text(text: str, tokens: TokenMap) -> tuple[str, list[str]]:
    """Replace every known token in ``text`` by its real value (analyst reveal).

    Returns the text and the tokens that were revealed (for the audit log). Unknown tokens are
    left as they are.
    """
    revealed: list[str] = []

    def sub(m: re.Match[str]) -> str:
        value = tokens.reveal(m.group())
        if value is None:
            return m.group()
        revealed.append(m.group())
        return value

    return TOKEN_RE.sub(sub, text), sorted(set(revealed))
