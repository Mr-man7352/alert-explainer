"""Explain one alert end to end (blueprint §3 request flow, steps 3–6; Days 8–9).

retrieve ATT&CK → pseudonymised payload → prompt → LLM (JSON schema) → validator →
on failure, **one** retry with the failure list as feedback → on a second failure, the template.

The LLM never sees the real identifiers, the ground truth or the attribution scores, and its
answer is only shown if every validator check passes. Every attempt (raw text, latency,
validator result) is kept in the ``ExplanationRecord`` so failure rates can be measured.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from alert_explainer.explain.attack_kb import KnowledgeBase
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.llm import LLMClient, LLMError
from alert_explainer.explain.payload import llm_payload
from alert_explainer.explain.prompts import (
    PROMPT_VERSION,
    build_messages,
    feedback_message,
    output_schema,
    prompt_hash,
)
from alert_explainer.explain.retrieve import Retrieval, Retriever
from alert_explainer.explain.schemas import Alert, Explanation
from alert_explainer.explain.validator import (
    Failure,
    ValidationResult,
    canonical_explanation,
    validate,
    validate_explanation,
)
from alert_explainer.privacy.pseudonymise import Pseudonymiser, TokenMap

MAX_RAW_CHARS = 20_000  # stored per attempt; anything longer is a flood and is cut


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Attempt(_Frozen):
    raw: str
    latency_s: float
    validation: ValidationResult
    # Answered from recorded responses (``CachedClient``): its latency is not a model call's, so
    # the evaluation leaves it out of the latency figures.
    cached: bool = False


class LLMMeta(_Frozen):
    backend: str
    model: str
    digest: str | None = None
    temperature: float | None = None
    seed: int | None = None


class ExplanationRecord(_Frozen):
    alert_id: str
    family: str
    severity: str
    confidence: float
    source: Literal["llm", "template"]
    explanation: Explanation
    shown_validation: ValidationResult  # the validator re-run on what is shown (must pass)
    attempts: list[Attempt] = Field(default_factory=list)
    llm: LLMMeta | None = None
    prompt_version: str
    prompt_hash: str
    payload: dict[str, Any]  # exactly what the LLM saw (pseudonymised)
    technique_names: dict[str, str]
    ambiguous: bool
    total_latency_s: float
    created_at: str

    @property
    def first_attempt_passed(self) -> bool:
        return bool(self.attempts) and self.attempts[0].validation.passed


class Explainer:
    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMClient | None,
        retriever: Retriever | None = None,
        tokens: TokenMap | Pseudonymiser | None = None,
        max_attempts: int = 2,
    ) -> None:
        """``tokens``: a ``Pseudonymiser`` (Presidio + inventory deny-lists; what the CLI and the
        API use) or a bare ``TokenMap`` (structured fields + the regex pass on free text)."""
        self.kb = kb
        self.llm = llm
        self.retriever = retriever or Retriever(kb)
        self.tokens: TokenMap | Pseudonymiser = tokens if tokens is not None else TokenMap()
        self.max_attempts = max_attempts
        self.schema = output_schema()
        self.prompt_hash = prompt_hash()

    def prepare(self, alert: Alert) -> tuple[Retrieval, dict[str, Any], list[dict[str, str]]]:
        retrieval = self.retriever.retrieve(alert)
        if retrieval.candidate_ids:
            alert = self.retriever.with_candidates(alert, retrieval)
        payload = llm_payload(alert, self.tokens)
        return retrieval, payload, build_messages(payload, retrieval.techniques)

    def explain(self, alert: Alert) -> ExplanationRecord:
        t0 = time.perf_counter()
        retrieval, payload, messages = self.prepare(alert)
        names = {t.id: t.name for t in retrieval.techniques}
        attempts: list[Attempt] = []
        shown: Explanation | None = None
        for _ in range(self.max_attempts if self.llm is not None else 0):
            assert self.llm is not None  # noqa: S101 - loop only runs with an LLM
            a0 = time.perf_counter()
            try:
                raw = self.llm.complete(messages, self.schema)
                expl, result = validate(raw, payload, names)
            except LLMError as e:
                raw, expl = "", None
                result = ValidationResult(
                    passed=False, failures=[Failure(check="llm_error", detail=str(e)[:300])]
                )
            attempts.append(
                Attempt(
                    raw=raw[:MAX_RAW_CHARS],
                    latency_s=round(time.perf_counter() - a0, 3),
                    validation=result,
                    cached=bool(getattr(self.llm, "last_hit", False)),
                )
            )
            if result.passed and expl is not None:
                shown = canonical_explanation(expl)  # "Host 02" → "HOST_02"
                break
            if result.checks_failed == ["llm_error"]:
                break  # the server is down; retrying the same call will not help
            messages = [
                *messages,
                {"role": "assistant", "content": raw[:4000]},
                {"role": "user", "content": feedback_message([str(f) for f in result.failures])},
            ]
        source: Literal["llm", "template"] = "llm" if shown is not None else "template"
        if shown is None:
            shown = template_explanation(payload, retrieval.techniques)
        info = self.llm.info() if self.llm is not None else None
        return ExplanationRecord(
            alert_id=alert.alert_id,
            family=alert.family,
            severity=alert.severity,
            confidence=alert.confidence,
            source=source,
            explanation=shown,
            shown_validation=validate_explanation(shown, payload, names),
            attempts=attempts,
            llm=None if info is None else LLMMeta(**info.__dict__),
            prompt_version=PROMPT_VERSION,
            prompt_hash=self.prompt_hash,
            payload=payload,
            technique_names=names,
            ambiguous=retrieval.ambiguous,
            total_latency_s=round(time.perf_counter() - t0, 3),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
