"""Explanation metrics (blueprint §2 and §11.1–11.2; Day 9). ``uv run ae eval-explanations``.

The stored raw LLM outputs are **re-validated with the current validator**, so a validator
change can be measured on the same outputs without calling the model again. (The retry prompt
was built from the validator of the original run; that only affects second attempts.)

Reported:
- validator pass rate of the first attempt, pass rate within the attempt budget, fallback rate,
  and how often each check failed;
- **direction accuracy**: of the evidence entries that call a value high or low, the share that
  agree with its percentile among normal flows (raw outputs, all attempts);
- **indicator precision**: of the IPs, tokens, ports and technique IDs mentioned in parsed LLM
  outputs, the share that exist in the input (before validation, i.e. what the model really does);
- **correct ATT&CK technique**: shown explanations of true attacks whose ``technique_id`` is
  correct for the flow's raw label (``LABEL_EXPECTED_TECHNIQUES``), with the ceiling set by the
  alert's permitted techniques. BENIGN false positives have no correct technique and are counted
  separately;
- **readability** of the manager view (Flesch Reading Ease, word counts);
- latency per LLM call and per alert;
- that every *shown* explanation passes the validator (true by construction; checked anyway).
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alert_explainer.explain.attack_kb import LABEL_EXPECTED_TECHNIQUES
from alert_explainer.explain.explainer import ExplanationRecord
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.prompts import MANAGER_EXAMPLE
from alert_explainer.explain.readability import flesch_reading_ease, words
from alert_explainer.explain.retrieve import TechniqueRef
from alert_explainer.explain.schemas import Alert, Explanation
from alert_explainer.explain.validator import (
    CHECKS,
    direction_claims,
    indicator_stats,
    validate,
    validate_explanation,
)

PLAIN_ENGLISH = 60.0


def load_records(path: Path) -> list[ExplanationRecord]:
    return [
        ExplanationRecord.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _sentence(text: str) -> str:
    t = text.strip()
    return t if not t or t.endswith((".", "!", "?")) else f"{t}."


def manager_text(e: Explanation) -> str:
    """The three body fields as one text. Each field ends a sentence even without a full stop:
    otherwise a model that drops final full stops reads as one 50-word sentence (Flesch < 0)."""
    m = e.manager
    return " ".join(
        _sentence(t) for t in (m.what_happened, m.business_impact, m.recommended_action)
    )


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _median(xs: Sequence[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def _p90(xs: Sequence[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(0.9 * len(s)))], 3)


_SENT = re.compile(r"(?<=[.!?])\s+")
EXAMPLE_SENTENCES = frozenset(
    s.strip().casefold() for v in MANAGER_EXAMPLE.values() for s in _SENT.split(v) if s.strip()
)


def copies_example(e: Explanation) -> bool:
    """True if any manager-view sentence is a verbatim sentence of the prompt's style example."""
    m = e.manager
    texts = [m.headline, m.what_happened, m.business_impact, m.recommended_action]
    return any(s.strip().casefold() in EXAMPLE_SENTENCES for t in texts for s in _SENT.split(t))


def _readability(items: Iterable[Explanation]) -> dict[str, Any]:
    exps = list(items)
    scores, wh = [], []
    for e in exps:
        s = flesch_reading_ease(manager_text(e))
        if s is not None:
            scores.append(s)
        wh.append(len(words(e.manager.what_happened)))
    return {
        "n": len(scores),
        "copies_example_sentence": _rate(sum(copies_example(e) for e in exps), len(exps)),
        "flesch_mean": round(statistics.fmean(scores), 1) if scores else None,
        "flesch_median": _median(scores),
        "share_plain_english": _rate(sum(s >= PLAIN_ENGLISH for s in scores), len(scores)),
        "what_happened_words_median": _median([float(w) for w in wh]),
    }


def evaluate_records(
    records: Sequence[ExplanationRecord], alerts: dict[str, Alert]
) -> dict[str, Any]:
    first_fail: Counter[str] = Counter()
    any_fail: Counter[str] = Counter()
    n_llm = first_pass = pass_any = 0
    mentioned = valid = clean_outputs = parsed_outputs = 0
    dir_n = dir_ok = 0
    llm_tech_ok = llm_tech_n = 0
    call_latency: list[float] = []
    alert_latency: list[float] = []
    shown_ok = 0
    sources: Counter[str] = Counter()
    tech_ok = tech_n = ceiling_ok = 0
    n_benign_fp = 0
    per_family: dict[str, Counter[str]] = defaultdict(Counter)
    shown_by_source: dict[str, list[Explanation]] = defaultdict(list)

    for r in records:
        alert = alerts.get(r.alert_id)
        true_label = alert.provenance.true_label if alert else None
        expected = LABEL_EXPECTED_TECHNIQUES.get(true_label or "", frozenset())
        fam = per_family[r.family]
        fam["n"] += 1
        if not any(att.cached for att in r.attempts):
            alert_latency.append(r.total_latency_s)

        passed_at: int | None = None
        for i, att in enumerate(r.attempts):
            if not att.cached:  # a replayed answer takes microseconds, not a model call
                call_latency.append(att.latency_s)
            if att.validation.checks_failed == ["llm_error"]:
                result, expl = att.validation, None
            else:
                expl, result = validate(att.raw, r.payload, r.technique_names)
            for check in dict.fromkeys(f.check for f in result.failures):
                any_fail[check] += 1
                if i == 0:
                    first_fail[check] += 1
            if expl is not None:
                parsed_outputs += 1
                n, ok, unknown = indicator_stats(expl, r.payload)
                mentioned, valid = mentioned + n, valid + ok
                clean_outputs += not unknown
                claims = direction_claims(expl, r.payload)
                dir_n, dir_ok = dir_n + len(claims), dir_ok + sum(c[4] for c in claims)
                if i == 0 and expected:
                    llm_tech_n += 1
                    llm_tech_ok += expl.analyst.technique_id in expected
            if result.passed and passed_at is None:
                passed_at = i
        if r.attempts:
            n_llm += 1
            first_pass += passed_at == 0
            pass_any += passed_at is not None
            fam["llm_first_pass"] += passed_at == 0

        source = "llm" if passed_at is not None else "template"
        shown = r.explanation if source == r.source else None
        if shown is None:  # the re-validation disagrees with the run: rebuild what would be shown
            if source == "llm":
                parsed = validate(r.attempts[passed_at or 0].raw, r.payload, r.technique_names)[0]
                assert parsed is not None  # noqa: S101 - it passed, so it parsed
                shown = parsed
            else:
                refs = [
                    TechniqueRef(t, n, (), "", (), (), "", "mapping")
                    for t, n in r.technique_names.items()
                    if t in r.payload.get("allowed_techniques", [])
                ]
                shown = template_explanation(r.payload, refs)
        sources[source] += 1
        fam[source] += 1
        shown_by_source[source].append(shown)
        shown_ok += validate_explanation(shown, r.payload, r.technique_names).passed

        if true_label == "BENIGN":
            n_benign_fp += 1
        elif expected:
            tech_n += 1
            tech_ok += shown.analyst.technique_id in expected
            ceiling_ok += bool(expected & set(r.payload.get("allowed_techniques", [])))

    all_shown = [e for v in shown_by_source.values() for e in v]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_alerts": len(records),
        "llm": records[0].llm.model_dump() if records and records[0].llm else None,
        "prompt_version": records[0].prompt_version if records else None,
        "prompt_hash": records[0].prompt_hash if records else None,
        "shown": dict(sources),
        "fallback_rate": _rate(sources["template"], len(records)),
        "validator": {
            "n_alerts_with_llm": n_llm,
            "first_attempt_pass_rate": _rate(first_pass, n_llm),
            "pass_rate_within_budget": _rate(pass_any, n_llm),
            "first_attempt_failures": {
                c: first_fail[c] for c in (*CHECKS, "llm_error") if first_fail[c]
            },
            "all_attempt_failures": {c: any_fail[c] for c in (*CHECKS, "llm_error") if any_fail[c]},
            "shown_pass_rate": _rate(shown_ok, len(records)),
        },
        "faithfulness": {
            "parsed_llm_outputs": parsed_outputs,
            "indicators_mentioned": mentioned,
            "indicator_precision": _rate(valid, mentioned),
            "outputs_with_only_known_indicators": _rate(clean_outputs, parsed_outputs),
            "direction_claims": dir_n,
            "direction_accuracy": _rate(dir_ok, dir_n),
        },
        "technique": {
            "n_true_attacks": tech_n,
            "n_benign_false_positives": n_benign_fp,
            "correct_rate_shown": _rate(tech_ok, tech_n),
            "ceiling": _rate(ceiling_ok, tech_n),
            "correct_rate_llm_first_attempt": _rate(llm_tech_ok, llm_tech_n),
        },
        "readability": {
            "all_shown": _readability(all_shown),
            **{f"{k}_shown": _readability(v) for k, v in sorted(shown_by_source.items())},
        },
        "latency_s": {
            "llm_call_median": _median(call_latency),
            "llm_call_p90": _p90(call_latency),
            "llm_calls_timed": len(call_latency),
            "llm_calls_replayed": sum(att.cached for r in records for att in r.attempts),
            "per_alert_median": _median(alert_latency),
        },
        "per_family": {k: dict(v) for k, v in sorted(per_family.items())},
    }


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, float) and 0 <= v <= 1:
        return f"{v:.0%}"
    return str(v)


def _secs(v: float | None) -> str:
    return "–" if v is None else f"{v:.3f}"


def metrics_markdown(m: dict[str, Any], model: str) -> str:
    v, f, t, lat = m["validator"], m["faithfulness"], m["technique"], m["latency_s"]
    llm = m["llm"] or {"backend": "none", "model": "template only"}
    lines = [
        f"# Explanation metrics ({model} alerts)",
        "",
        f"Generated by `uv run ae eval-explanations --model {model}` at {m['generated_at']}. "
        f"LLM: {llm['backend']} `{llm['model']}`"
        + (f" (digest `{str(llm.get('digest'))[:12]}`)" if llm.get("digest") else "")
        + f"; prompt {m['prompt_version']} `{m['prompt_hash']}`.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Alerts explained | {m['n_alerts']} |",
        f"| Validator pass rate, first attempt | {_fmt(v['first_attempt_pass_rate'])} |",
        f"| Validator pass rate within budget (1 retry) | {_fmt(v['pass_rate_within_budget'])} |",
        f"| Template fallback rate | {_fmt(m['fallback_rate'])} |",
        f"| Indicator precision (raw LLM outputs) | {_fmt(f['indicator_precision'])} "
        f"of {f['indicators_mentioned']} mentioned |",
        f"| Raw outputs mentioning only known indicators | {_fmt(f['outputs_with_only_known_indicators'])} |",
        f"| Evidence high/low claims consistent with the data (raw outputs) | "
        f"{_fmt(f.get('direction_accuracy'))} of {f.get('direction_claims', 0)} claims |",
        f"| Correct ATT&CK technique, shown (true attacks) | {_fmt(t['correct_rate_shown'])} "
        f"(ceiling {_fmt(t['ceiling'])}, n = {t['n_true_attacks']}) |",
        f"| Correct technique, LLM first attempt | {_fmt(t['correct_rate_llm_first_attempt'])} |",
        f"| Manager view Flesch Reading Ease, median | {_fmt(m['readability']['all_shown']['flesch_median'])} |",
        f"| Manager views ≥ 60 (plain English) | {_fmt(m['readability']['all_shown']['share_plain_english'])} |",
        f"| Manager views reusing a sentence of the prompt's style example | "
        f"{_fmt(m['readability']['all_shown'].get('copies_example_sentence'))} |",
        f"| LLM call latency, median / p90 (s) | {_secs(lat['llm_call_median'])} / {_secs(lat['llm_call_p90'])}"
        + (
            f" ({lat['llm_calls_timed']} live calls; {lat['llm_calls_replayed']} replayed, not timed)"
            if lat.get("llm_calls_replayed")
            else ""
        )
        + " |",
        f"| Shown explanations passing the validator | {_fmt(v['shown_pass_rate'])} |",
        "",
        f"BENIGN false positives among the alerts: {t['n_benign_false_positives']} (no technique is correct for them).",
        "",
        "## Validator failures (first attempt)",
        "",
        "| Check | Failed |",
        "|---|---|",
        *[f"| {c} | {n} |" for c, n in v["first_attempt_failures"].items()],
        "",
        "## Readability by source",
        "",
        "| Shown | n | Flesch median | ≥ 60 | what_happened words (median) |",
        "|---|---|---|---|---|",
        *[
            f"| {k.removesuffix('_shown')} | {r['n']} | {_fmt(r['flesch_median'])} | "
            f"{_fmt(r['share_plain_english'])} | {_fmt(r['what_happened_words_median'])} |"
            for k, r in m["readability"].items()
        ],
        "",
        "## Per family",
        "",
        "| Family | n | LLM pass, 1st attempt | Shown: LLM | Shown: template |",
        "|---|---|---|---|---|",
        *[
            f"| {fam} | {c.get('n', 0)} | {c.get('llm_first_pass', 0)} | {c.get('llm', 0)} | {c.get('template', 0)} |"
            for fam, c in m["per_family"].items()
        ],
        "",
    ]
    return "\n".join(lines)


def run_eval(
    records_path: Path, alerts_path: Path, reports_dir: Path, model: str
) -> dict[str, Any]:
    records = load_records(records_path)
    alerts = {a["alert_id"]: Alert.model_validate(a) for a in json.loads(alerts_path.read_text())}
    m = evaluate_records(records, alerts)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"explanation_metrics_{model}"
    (reports_dir / f"{stem}.json").write_text(json.dumps(m, indent=2) + "\n")
    (reports_dir / f"{stem}.md").write_text(metrics_markdown(m, model))
    return m
