"""Day 9: the template explanation always passes the validator."""

import itertools

import pytest

from alert_explainer.explain.attack_kb import FAMILY_TECHNIQUES
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.payload import llm_payload
from alert_explainer.explain.readability import flesch_reading_ease
from alert_explainer.explain.retrieve import Retriever, TechniqueIndex, TfidfEmbedder
from alert_explainer.explain.validator import validate_explanation
from alert_explainer.privacy.pseudonymise import TokenMap
from tests.unit.explain_fixtures import _alert, make_kb

KB = make_kb()
INDEX = TechniqueIndex(KB, TfidfEmbedder([t.embedding_text() for t in KB.techniques.values()]))


@pytest.mark.parametrize(
    ("family", "confidence", "side", "severity", "port"),
    list(
        itertools.product(
            sorted(FAMILY_TECHNIQUES), [0.3, 0.95], ["src", "dst"], ["Low", "Critical"], [22, 50001]
        )
    ),
)
def test_template_passes_validator(
    family: str, confidence: float, side: str, severity: str, port: int
) -> None:
    alert = _alert(
        family, confidence, affected_asset=side, severity=severity, dst_port=port,
        dst_host=None if side == "src" else "web-01", timestamp="2017-07-05T10:02:11",
    )  # fmt: skip
    retrieval = Retriever(KB, INDEX).retrieve(alert)
    if retrieval.candidate_ids:
        alert = Retriever(KB).with_candidates(alert, retrieval)
    payload = llm_payload(alert, TokenMap())
    expl = template_explanation(payload, retrieval.techniques)
    names = {t.id: t.name for t in retrieval.techniques}
    result = validate_explanation(expl, payload, names)
    assert result.passed, result.failures
    assert expl.manager.severity_echo == severity
    assert expl.analyst.technique_id == FAMILY_TECHNIQUES[family][0]
    score = flesch_reading_ease(expl.manager.what_happened)
    assert score is not None and score > 30
    if confidence < 0.6:
        assert "lead to check" in expl.analyst.false_positive_considerations
