"""Days 8–9: explainer flow (retry, fallback), LLM clients, batch run and metrics."""

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from alert_explainer.explain.evaluate import evaluate_records, load_records
from alert_explainer.explain.explainer import Explainer
from alert_explainer.explain.llm import (
    LLMError,
    OllamaClient,
    RecordingClient,
    ReplayClient,
)
from alert_explainer.explain.retrieve import Retriever
from alert_explainer.explain.run import run_explain, select_alerts
from alert_explainer.explain.schemas import Alert
from tests.unit.explain_fixtures import (
    REAL_VALUES,
    FakeLLM,
    ScriptedLLM,
    _alert,
    good_answer,
    make_kb,
)

KB = make_kb()
ALERT = _alert("BruteForce")


def _good_for(alert: Alert) -> str:
    _, payload, _ = Explainer(KB, None).prepare(alert)
    names = {t.id: t.name for t in Retriever(KB).retrieve(alert).techniques}
    return json.dumps(good_answer(payload, names))


def _bad_for(alert: Alert) -> str:
    a = json.loads(_good_for(alert))
    a["manager"]["severity_echo"] = "Low"
    return json.dumps(a)


def test_first_attempt_passes() -> None:
    llm = ScriptedLLM(_good_for(ALERT))
    r = Explainer(KB, llm).explain(ALERT)
    assert r.source == "llm" and len(r.attempts) == 1 and r.first_attempt_passed
    assert r.shown_validation.passed and r.llm is not None and r.llm.model == "scripted"
    assert r.prompt_hash and r.payload["dst_host"] == "HOST_01"


def test_retry_with_feedback_then_pass() -> None:
    llm = ScriptedLLM(_bad_for(ALERT), _good_for(ALERT))
    r = Explainer(KB, llm).explain(ALERT)
    assert r.source == "llm" and len(r.attempts) == 2 and not r.first_attempt_passed
    assert r.attempts[0].validation.checks_failed == ["severity"]
    retry = llm.calls[1]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]
    assert "severity_echo is Low, must be Medium" in retry[-1]["content"]


def test_two_failures_fall_back_to_template() -> None:
    llm = ScriptedLLM("not json", _bad_for(ALERT))
    r = Explainer(KB, llm).explain(ALERT)
    assert r.source == "template" and len(r.attempts) == 2
    assert r.attempts[0].validation.checks_failed == ["schema"]
    assert r.shown_validation.passed and r.explanation.manager.severity_echo == ALERT.severity


def test_llm_error_falls_back_without_retry() -> None:
    llm = ScriptedLLM(LLMError("connection refused"))
    r = Explainer(KB, llm).explain(ALERT)
    assert r.source == "template" and len(r.attempts) == 1
    assert r.attempts[0].validation.checks_failed == ["llm_error"]


def test_no_llm_means_template() -> None:
    r = Explainer(KB, None).explain(ALERT)
    assert r.source == "template" and r.attempts == [] and r.llm is None


def test_no_real_identifier_or_ground_truth_reaches_the_llm() -> None:
    llm = ScriptedLLM("{}", "{}")
    Explainer(KB, llm).explain(_alert("PortScan", context_text="host web-01 owned by j.smith"))
    sent = json.dumps(llm.calls)
    # Day 10: the hostname and username in the free text are redacted too (they are known from
    # the alert's own structured fields, so even the bare TokenMap catches them)
    assert not any(v in sent for v in REAL_VALUES)
    assert "true_label" not in sent and "provenance" not in sent and "row_id" not in sent


def test_record_and_replay(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    msgs = [{"role": "user", "content": "hi"}]
    rec = RecordingClient(ScriptedLLM("answer-1"), path)
    assert rec.complete(msgs, {"type": "object"}) == "answer-1"
    replay = ReplayClient(path)
    assert replay.info().model == "scripted" and replay.info().backend == "replay"
    assert replay.complete(msgs, {"type": "object"}) == "answer-1"
    with pytest.raises(LLMError, match="no recorded response"):
        replay.complete([{"role": "user", "content": "changed"}], {"type": "object"})
    with pytest.raises(LLMError):
        ReplayClient(tmp_path / "missing.jsonl")


class _Resp(io.BytesIO):
    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_ollama_client(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> _Resp:
        if req.full_url.endswith("/api/tags"):
            body = {"models": [{"name": "qwen2.5:7b-instruct", "digest": "sha256:feed"}]}
        else:
            sent.append(json.loads(req.data))  # type: ignore[arg-type]
            body = {"message": {"role": "assistant", "content": '{"ok": 1}'}}
        return _Resp(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OllamaClient("http://localhost:11434", "qwen2.5:7b-instruct", temperature=0.1, seed=7)
    assert client.check().digest == "sha256:feed"
    assert client.complete([{"role": "user", "content": "x"}], {"type": "object"}) == '{"ok": 1}'
    body = sent[0]
    assert body["format"] == {"type": "object"} and body["stream"] is False
    assert body["options"]["temperature"] == 0.1 and body["options"]["seed"] == 7

    with pytest.raises(LLMError, match=r"ollama pull llama3\.2:3b"):
        OllamaClient(model="llama3.2:3b").check()

    def down(req: urllib.request.Request, timeout: float) -> _Resp:
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", down)
    with pytest.raises(LLMError, match="Cannot reach Ollama"):
        client.complete([], {})
    with pytest.raises(ValueError):
        OllamaClient("file:///etc/passwd")


def _alerts() -> list[Alert]:
    out = []
    for i, (fam, label, conf) in enumerate(
        [
            ("BruteForce", "SSH-Patator", 0.99),
            ("BruteForce", "BENIGN", 0.95),
            ("PortScan", "PortScan", 0.97),
            ("PortScan", "PortScan", 0.5),
            ("DoS", "DoS Hulk", 0.9),
            ("Bot", "Bot", 0.4),
        ]
    ):
        out.append(
            _alert(fam, conf, alert_id=f"a-{i:07d}", provenance={"row_id": i, "true_label": label})
        )
    return out


def test_select_alerts_is_stratified_and_ambiguous_first() -> None:
    chosen = select_alerts(_alerts(), 4)
    assert [a.family for a in chosen] == ["Bot", "BruteForce", "DoS", "PortScan"]
    assert chosen[3].confidence == 0.5  # the ambiguous PortScan alert comes first


def test_run_and_metrics(tmp_path: Path) -> None:
    alerts_path = tmp_path / "alerts.json"
    alerts_path.write_text(json.dumps([a.model_dump() for a in _alerts()]))
    result = run_explain(
        alerts_path, KB, FakeLLM(invent_ip_every=2), tmp_path / "out", tmp_path / "rep", "lgbm", n=6
    )
    m = result["metrics"]
    assert m["n_alerts"] == 6 and m["validator"]["shown_pass_rate"] == 1.0
    # every 2nd first attempt invents an IP; the retry (no invention) passes, so nothing falls back
    assert m["validator"]["first_attempt_pass_rate"] == 0.5
    assert m["validator"]["pass_rate_within_budget"] == 1.0 and m["fallback_rate"] == 0.0
    assert m["validator"]["first_attempt_failures"] == {"indicators": 3}
    assert 0 < m["faithfulness"]["indicator_precision"] < 1
    assert m["technique"]["n_benign_false_positives"] == 1
    assert m["technique"]["correct_rate_shown"] == 1.0 and m["technique"]["ceiling"] == 1.0
    assert m["readability"]["all_shown"]["flesch_median"] is not None
    md = (tmp_path / "rep" / "explanations_lgbm.md").read_text()
    assert "### Manager view" in md and not any(v in md for v in REAL_VALUES)
    assert (tmp_path / "rep" / "explanation_metrics_lgbm.md").exists()

    # re-evaluation from the stored records gives the same headline numbers
    records = load_records(Path(result["records_path"]))
    alerts = {a.alert_id: a for a in _alerts()}
    again = evaluate_records(records, alerts)
    assert again["validator"] == m["validator"] and again["technique"] == m["technique"]


def test_copies_example_detects_verbatim_sentences() -> None:
    from alert_explainer.explain.evaluate import copies_example
    from alert_explainer.explain.prompts import MANAGER_EXAMPLE
    from alert_explainer.explain.schemas import Explanation

    a = json.loads(_good_for(ALERT))
    assert not copies_example(Explanation.model_validate(a))
    a["manager"]["business_impact"] = MANAGER_EXAMPLE["business_impact"]
    assert copies_example(Explanation.model_validate(a))


def test_template_only_run(tmp_path: Path) -> None:
    alerts_path = tmp_path / "alerts.json"
    alerts_path.write_text(json.dumps([a.model_dump() for a in _alerts()]))
    m = run_explain(alerts_path, KB, None, tmp_path / "o", tmp_path / "r", "mlp", n=3)["metrics"]
    assert m["shown"] == {"template": 3} and m["validator"]["first_attempt_pass_rate"] is None


def test_shown_answer_uses_exact_token_spellings() -> None:
    """A passing answer that writes "Host_01" is shown as "HOST_01", so an analyst's reveal maps it."""
    good = json.loads(_good_for(ALERT))
    good["manager"]["headline"] = good["manager"]["headline"].replace("HOST_", "Host_")
    r = Explainer(KB, ScriptedLLM(json.dumps(good))).explain(ALERT)
    assert r.source == "llm" and "HOST_01" in r.explanation.manager.headline
    assert "Host_" not in r.explanation.model_dump_json()
