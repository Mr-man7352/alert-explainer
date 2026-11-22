"""Batch explanation run (Day 8): ``uv run ae explain --model lgbm --n 20``.

Selects N alerts stratified by family (round-robin over families; within a family, ambiguous
alerts first so the embedding-fallback path is exercised, then file order), explains each with
the configured LLM, and writes:

- ``data/explanations/explanations_<model>.jsonl``: one ``ExplanationRecord`` per alert (raw
  outputs, validator results, latencies, the exact pseudonymised payload). Git-ignored.
- ``data/explanations/responses_<model>.jsonl``: recorded model responses, for replay in CI.
- ``reports/explanations_<model>.md``: the manager and analyst views side by side, readable on
  GitHub. It contains only tokens (``HOST_03``), never the synthetic identities.
- ``reports/explanation_metrics_<model>.{json,md}``: the Day 9 metrics for the run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from alert_explainer.explain.attack_kb import KnowledgeBase
from alert_explainer.explain.evaluate import run_eval
from alert_explainer.explain.explainer import Explainer, ExplanationRecord
from alert_explainer.explain.llm import LLMClient
from alert_explainer.explain.retrieve import Retriever, is_ambiguous
from alert_explainer.explain.schemas import Alert


def select_alerts(alerts: Sequence[Alert], n: int) -> list[Alert]:
    by_family: dict[str, list[Alert]] = defaultdict(list)
    for a in alerts:
        by_family[a.family].append(a)
    queues = {
        fam: sorted(items, key=lambda a: not is_ambiguous(a))  # stable: ambiguous first
        for fam, items in sorted(by_family.items())
    }
    out: list[Alert] = []
    while len(out) < n and any(queues.values()):
        for fam in list(queues):
            if queues[fam] and len(out) < n:
                out.append(queues[fam].pop(0))
    return out


def _bullets(items: Sequence[str]) -> list[str]:
    return [f"{i}. {s}" for i, s in enumerate(items, 1)]


def record_markdown(r: ExplanationRecord) -> str:
    e, p = r.explanation, r.payload
    m, a = e.manager, e.analyst
    status = (
        "LLM, passed first time"
        if r.source == "llm" and r.first_attempt_passed
        else "LLM, passed after retry"
        if r.source == "llm"
        else "template fallback"
    )
    failed = [", ".join(att.validation.checks_failed) or "–" for att in r.attempts]
    lines = [
        f"## {r.alert_id} · {r.family} · {r.severity} · confidence {r.confidence:.2f}",
        "",
        f"**Shown:** {status}. "
        + (f"Validator failures per attempt: {' | '.join(failed)}. " if r.attempts else "")
        + f"Flow: {p.get('src_ip')} → {p.get('dst_ip')} ({p.get('dst_host', '–')}) "
        f"port {p['dst_port']}/{p['protocol']}. Techniques allowed: "
        f"{', '.join(p.get('allowed_techniques', []))}"
        + (
            f"; candidates: {', '.join(p['candidate_techniques'])}"
            if p.get("candidate_techniques")
            else ""
        )
        + ".",
        "",
        "### Manager view",
        "",
        f"**{m.headline}**",
        "",
        f"- *What happened:* {m.what_happened}",
        f"- *Business impact:* {m.business_impact}",
        f"- *Recommended action:* {m.recommended_action}",
        f"- *Severity:* {m.severity_echo}",
        "",
        "### Analyst view",
        "",
        a.summary,
        "",
        f"**Technique:** {a.technique_id} {a.technique_name}",
        "",
        "| Feature | Value | Why it matters |",
        "|---|---|---|",
        *[f"| {ev.feature} | {ev.value:g} | {ev.why_it_matters} |" for ev in a.evidence],
        "",
        "**Investigation steps**",
        "",
        *_bullets(a.investigation_steps),
        "",
        f"**False-positive considerations:** {a.false_positive_considerations}",
        "",
    ]
    return "\n".join(lines)


def run_explain(
    alerts_path: Path,
    kb: KnowledgeBase,
    llm: LLMClient | None,
    out_dir: Path,
    reports_dir: Path,
    model: str,
    n: int = 20,
    retriever: Retriever | None = None,
    max_attempts: int = 2,
    tag: str = "",
) -> dict[str, Any]:
    alerts = [Alert.model_validate(a) for a in json.loads(alerts_path.read_text())]
    chosen = select_alerts(alerts, n)
    explainer = Explainer(kb, llm, retriever=retriever, max_attempts=max_attempts)
    name = f"{model}{f'_{tag}' if tag else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / f"explanations_{name}.jsonl"
    records: list[ExplanationRecord] = []
    with records_path.open("w", encoding="utf-8") as fh:
        for i, alert in enumerate(chosen, 1):
            r = explainer.explain(alert)
            records.append(r)
            fh.write(r.model_dump_json() + "\n")
            fh.flush()
            fails = " | ".join(",".join(a.validation.checks_failed) or "ok" for a in r.attempts)
            print(
                f"[{i:>2}/{len(chosen)}] {r.alert_id} {r.family:<10} {r.severity:<8} → "
                f"{r.source:<8} {len(r.attempts)} attempt(s) {r.total_latency_s:6.1f} s"
                + (f"  [{fails}]" if r.attempts else "")
            )
    reports_dir.mkdir(parents=True, exist_ok=True)
    head = (
        f"# Explanations: {len(records)} {model} alerts\n\n"
        f"Generated by `uv run ae explain --model {model}`. LLM: "
        + (
            f"{records[0].llm.backend} `{records[0].llm.model}`"
            if records and records[0].llm
            else "none (template only)"
        )
        + f"; prompt {explainer.prompt_hash}. Identifiers are pseudonymised tokens; the "
        "synthetic hostnames and usernames never reach the model.\n\n"
    )
    (reports_dir / f"explanations_{name}.md").write_text(
        head + "\n---\n\n".join(record_markdown(r) for r in records)
    )
    metrics = run_eval(records_path, alerts_path, reports_dir, name)
    return {"records_path": str(records_path), "metrics": metrics}
