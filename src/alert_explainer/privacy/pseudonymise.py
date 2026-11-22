"""Pseudonymise the structured identifiers of an alert before the LLM sees them (blueprint §8).

Day 8 version: **structured fields only** (IPs, hostnames, owners). The same real value always
gets the same token within a run (``192.168.10.50 → IP_02``), so explanations of related alerts
stay coherent and the validator can check that every token in an answer was in the input.

Day 10 adds Presidio for free text (``context_text``) and the Fernet-encrypted vault that makes
role-gated reveal possible. Until then the token map lives only in memory: nothing maps tokens
back to real values on disk, and the real values stay in the alert file.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal

Entity = Literal["ip", "host", "user"]
ENTITY_PREFIX: dict[str, str] = {"ip": "IP", "host": "HOST", "user": "USER"}
FIELD_ENTITY: dict[str, Entity] = {
    "src_ip": "ip",
    "dst_ip": "ip",
    "src_host": "host",
    "dst_host": "host",
    "src_owner": "user",
    "dst_owner": "user",
}
TOKEN_RE = re.compile(r"\b(?:IP|HOST|USER)_\d{2,}\b")


class TokenMap:
    """Stable value → token map, numbered in order of first appearance per entity type."""

    def __init__(self) -> None:
        self._forward: dict[tuple[str, str], str] = {}
        self._counts: Counter[str] = Counter()

    def token(self, entity: Entity, value: str) -> str:
        key = (entity, value)
        if key not in self._forward:
            self._counts[entity] += 1
            self._forward[key] = f"{ENTITY_PREFIX[entity]}_{self._counts[entity]:02d}"
        return self._forward[key]

    def real_values(self) -> set[str]:
        """Every real value tokenised so far (for leak tests: none may reach the LLM)."""
        return {value for _, value in self._forward}

    def __len__(self) -> int:
        return len(self._forward)
