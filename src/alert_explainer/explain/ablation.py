"""Full evaluation run and ablations (blueprint §11.1, §11.5; Day 14).

``uv run ae evaluate``: the production pipeline (ATT&CK grounding, delimited prompt, validator,
one retry, template fallback) on **all** built alerts, not the 20 of Day 9. Responses are cached
in the Day 9 recordings file, so the first 20 alerts are replayed and an interrupted run resumes.

``uv run ae ablation``: one table that switches each part off in turn, on the same alerts:

1. **No grounding, no validator.** The production prompt with the ATT&CK block and the
   ``allowed_techniques`` / ``candidate_techniques`` fields removed, and rule 5 changed to "pick
   the ATT&CK technique that best fits". One call per alert, shown as answered. Measures what
   the model knows about ATT&CK on its own (does it invent IDs? pick the right one?).
2. **Grounding, no validator.** The production prompt's *first* answer, shown as answered.
   No extra calls: the first attempts of the ``evaluate`` run.
3. **Grounding + validator** (production): what users see.
4. **Template only**: no LLM.
5. Optionally the production pipeline with **another local model** (``--extra-models``).

"Shown with a defect" uses the validator's checks as the oracle for conditions 1–2, which is
circular for condition 3 (0 by construction). Two columns do not depend on the validator: the
technique against the flow's **true label**, and whether a cited ID exists in ATT&CK at all.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from alert_explainer.explain.attack_kb import LABEL_EXPECTED_TECHNIQUES, KnowledgeBase
from alert_explainer.explain.evaluate import load_records, manager_text
from alert_explainer.explain.explainer import ExplanationRecord
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.llm import LLMClient, LLMError, Messages
from alert_explainer.explain.prompts import SYSTEM_PROMPT, USER_TEMPLATE, output_schema
from alert_explainer.explain.readability import flesch_reading_ease
from alert_explainer.explain.retrieve import TechniqueRef
from alert_explainer.explain.schemas import Alert, Explanation
from alert_explainer.explain.validator import (
    indicator_stats,
    validate,
    validate_explanation,
)

# --------------------------------------------------------------------------- ungrounded prompt

TECHNIQUE_FIELDS = ("allowed_techniques", "candidate_techniques")
UNGROUNDED_RULE_5 = (
    "5. technique_id must be the MITRE ATT&CK Enterprise technique or sub-technique ID that best "
    "fits this alert (for example T1234 or T1234.001), and technique_name its official ATT&CK "
    "name."
)
_RULE_5 = re.compile(r"^5\. .*$", re.MULTILINE)
_CANDIDATE_GUIDE = re.compile(r"^- candidate_techniques:.*\n?", re.MULTILINE)


def ungrounded_system_prompt() -> str:
    text, n = _RULE_5.subn(UNGROUNDED_RULE_5, SYSTEM_PROMPT, count=1)
    if n != 1:
        raise RuntimeError("SYSTEM_PROMPT has no rule 5 to replace; update the ablation prompt")
    return _CANDIDATE_GUIDE.sub("", text)


def ungrounded_user_template() -> str:
    text, n = re.subn(
        r"\n<REFERENCE_DATA>\n\{reference_json\}\n</REFERENCE_DATA>\n", "", USER_TEMPLATE
    )
    if n != 1:
        raise RuntimeError("USER_TEMPLATE has no REFERENCE_DATA block; update the ablation prompt")
    return text


def ungrounded_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k not in TECHNIQUE_FIELDS}


def ungrounded_messages(payload: dict[str, Any]) -> Messages:
    user = ungrounded_user_template().format(
        alert_json=json.dumps(ungrounded_payload(payload), indent=1, ensure_ascii=False)
    )
    return [
        {"role": "system", "content": ungrounded_system_prompt()},
        {"role": "user", "content": user},
    ]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class UngroundedRecord(_Frozen):
    alert_id: str
    family: str
    raw: str
    latency_s: float
    cached: bool
    error: str | None = None


def run_ungrounded(
    records: Sequence[ExplanationRecord], llm: LLMClient, out_path: Path
) -> list[UngroundedRecord]:
    """One ungrounded call per alert of the ``evaluate`` run (same pseudonymised payloads)."""
    schema = output_schema()
    out: list[UngroundedRecord] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(records, 1):
            t0 = time.perf_counter()
            raw, error = "", None
            try:
                raw = llm.complete(ungrounded_messages(r.payload), schema)
            except LLMError as e:
                error = str(e)[:300]
            row = UngroundedRecord(
                alert_id=r.alert_id,
                family=r.family,
                raw=raw[:20_000],
                latency_s=round(time.perf_counter() - t0, 3),
                cached=bool(getattr(llm, "last_hit", False)),
                error=error,
            )
            out.append(row)
            fh.write(row.model_dump_json() + "\n")
            fh.flush()
            print(
                f"[{i:>3}/{len(records)}] {r.alert_id} {r.family:<10} ungrounded "
                f"{'cached' if row.cached else f'{row.latency_s:6.1f} s'}"
                + (f"  ERROR {error}" if error else "")
            )
            if error and "Cannot reach Ollama" in error:
                raise SystemExit(error)
    return out


def load_ungrounded(path: Path) -> list[UngroundedRecord]:
    return [
        UngroundedRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --------------------------------------------------------------------------- scoring


@dataclass
class Shown:
    """What one condition would show for one alert (``None``: nothing usable)."""

    record: ExplanationRecord
    explanation: Explanation | None
    raw: str = ""
    latency_s: float | None = None  # model time for this alert in this condition, if live
    calls: int = 0
    fallback: bool = False


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def score(shown: Sequence[Shown], alerts: dict[str, Alert], kb: KnowledgeBase) -> dict[str, Any]:
    """The ablation columns for one condition."""
    n = len(shown)
    parsed = [s for s in shown if s.explanation is not None]
    tech_n = tech_ok = invented = name_wrong = 0
    defects: Counter[str] = Counter()
    n_defective = 0
    mentioned = known = 0
    fleschs: list[float] = []
    for s in shown:
        alert = alerts.get(s.record.alert_id)
        label = alert.provenance.true_label if alert else ""
        expected = LABEL_EXPECTED_TECHNIQUES.get(label or "", frozenset())
        e = s.explanation
        if e is None:
            n_defective += 1
            defects["no usable answer"] += 1
            if expected:
                tech_n += 1
            continue
        tid = e.analyst.technique_id
        if tid not in kb:
            invented += 1
        elif e.analyst.technique_name.strip().casefold() != kb[tid].name.casefold():
            name_wrong += 1
        if expected:
            tech_n += 1
            tech_ok += tid in expected
        result = validate_explanation(e, s.record.payload, s.record.technique_names, s.raw)
        if not result.passed:
            n_defective += 1
            for check in dict.fromkeys(result.checks_failed):
                defects[check] += 1
        m, ok, _ = indicator_stats(e, s.record.payload)
        mentioned, known = mentioned + m, known + ok
        f = flesch_reading_ease(manager_text(e))
        if f is not None:
            fleschs.append(f)
    lat = [s.latency_s for s in shown if s.latency_s is not None]
    return {
        "n_alerts": n,
        "llm_calls": sum(s.calls for s in shown),
        "usable_answer_rate": _rate(len(parsed), n),
        "correct_technique_rate": _rate(tech_ok, tech_n),
        "n_true_attacks": tech_n,
        "invented_technique_ids": invented,
        "technique_name_mismatches": name_wrong,
        "shown_with_defect_rate": _rate(n_defective, n),
        "defects_by_check": dict(defects.most_common()),
        "indicator_precision": _rate(known, mentioned),
        "indicators_mentioned": mentioned,
        "flesch_median": round(statistics.median(fleschs), 1) if fleschs else None,
        "plain_english_share": _rate(sum(f >= 60 for f in fleschs), len(fleschs)),
        "fallback_rate": _rate(sum(s.fallback for s in shown), n),
        "model_seconds_per_alert_median": round(statistics.median(lat), 1) if lat else None,
        "timed_alerts": len(lat),
    }


def _parse(raw: str, r: ExplanationRecord) -> Explanation | None:
    return validate(raw, r.payload, r.technique_names)[0] if raw else None


def production_shown(records: Sequence[ExplanationRecord]) -> list[Shown]:
    """What users see: re-validated with the current validator (as ``eval-explanations``)."""
    out = []
    for r in records:
        live = [a.latency_s for a in r.attempts if not a.cached]
        timed = sum(live) if r.attempts and len(live) == len(r.attempts) else None
        passed = None
        for a in r.attempts:
            expl, res = validate(a.raw, r.payload, r.technique_names)
            if res.passed and expl is not None:
                passed = (expl, a.raw)
                break
        if passed is not None:
            out.append(Shown(r, passed[0], passed[1], timed, len(r.attempts)))
        else:
            out.append(Shown(r, _template(r), "", timed, len(r.attempts), fallback=True))
    return out


def _template(r: ExplanationRecord) -> Explanation:
    """The template the record shows, rebuilt if the current validator rejects its LLM answer."""
    if r.source == "template":
        return r.explanation
    refs = [
        TechniqueRef(t, name, (), "", (), (), "", "mapping")
        for t, name in r.technique_names.items()
        if t in r.payload.get("allowed_techniques", [])
    ]
    return template_explanation(r.payload, refs)


def first_attempt_shown(records: Sequence[ExplanationRecord]) -> list[Shown]:
    out = []
    for r in records:
        a = r.attempts[0] if r.attempts else None
        raw = a.raw if a else ""
        lat = a.latency_s if a and not a.cached else None
        out.append(Shown(r, _parse(raw, r), raw, lat, 1 if a else 0))
    return out


def ungrounded_shown(
    records: Sequence[ExplanationRecord], rows: Sequence[UngroundedRecord]
) -> list[Shown]:
    by_id = {u.alert_id: u for u in rows}
    out = []
    for r in records:
        u = by_id.get(r.alert_id)
        if u is None:
            continue
        lat = None if u.cached or u.error else u.latency_s
        out.append(Shown(r, _parse(u.raw, r), u.raw, lat, 1))
    return out


def template_shown(records: Sequence[ExplanationRecord]) -> list[Shown]:
    return [Shown(r, r.explanation, "", None, 0, fallback=True) for r in records]


# --------------------------------------------------------------------------- report


def _fmt(v: Any, pct: bool = True) -> str:
    if v is None:
        return "–"
    if pct and isinstance(v, float) and 0 <= v <= 1:
        return f"{v:.0%}"
    return str(v)


COLUMNS = (
    ("LLM calls", "llm_calls", False),
    ("Usable answer", "usable_answer_rate", True),
    ("Correct technique (true label)", "correct_technique_rate", True),
    ("Invented technique IDs", "invented_technique_ids", False),
    ("Indicator precision", "indicator_precision", True),
    ("Shown with a defect", "shown_with_defect_rate", True),
    ("Flesch median", "flesch_median", False),
    ("Manager views ≥ 60", "plain_english_share", True),
    ("Template fallback", "fallback_rate", True),
    ("Model time / alert, median (s)", "model_seconds_per_alert_median", False),
)


def ablation_markdown(result: dict[str, Any]) -> str:
    rows = result["conditions"]
    lines = [
        f"# Ablation: what each part of the explainer contributes ({result['model']} alerts)",
        "",
        f"Generated by `uv run ae ablation` at {result['generated_at']}. Same "
        f"{result['n_alerts']} alerts and pseudonymised payloads in every row; "
        f"{result['n_true_attacks']} are true attacks (the rest are BENIGN false positives, which "
        "have no correct technique). Local model: "
        + ", ".join(f"`{m}`" for m in result["llm_models"])
        + ".",
        "",
        "| Condition | " + " | ".join(c[0] for c in COLUMNS) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]
    for row in rows:
        m = row["metrics"]
        lines.append(
            f"| {row['label']} | " + " | ".join(_fmt(m.get(k), p) for _, k, p in COLUMNS) + " |"
        )
    lines += [
        "",
        "- **Usable answer:** parses and matches the output schema.",
        "- **Correct technique:** the cited `technique_id` is right for the flow's *true* CIC-IDS2017 "
        "label (`LABEL_EXPECTED_TECHNIQUES`), over true attacks; independent of the validator.",
        "- **Invented technique IDs:** cited IDs that do not exist in ATT&CK Enterprise v20.1.",
        "- **Indicator precision:** of the IPs, tokens, ports and technique IDs the text mentions, "
        "the share present in the alert (or in its permitted techniques).",
        "- **Shown with a defect:** the shown explanation fails at least one validator check "
        "(or there is nothing to show). For the production row this is 0 by construction: the "
        "validator decides what is shown.",
        "- **Model time:** seconds of model calls per alert, over alerts whose calls were all live "
        "(replayed answers are not timed).",
        "",
        "## Defects by check (alerts)",
        "",
        "| Condition | Defects |",
        "|---|---|",
    ]
    for row in rows:
        d = row["metrics"]["defects_by_check"]
        lines.append(
            f"| {row['label']} | " + (", ".join(f"{k} {v}" for k, v in d.items()) or "none") + " |"
        )
    if result.get("missing"):
        lines += ["", "Not run yet: " + "; ".join(result["missing"]) + "."]
    lines.append("")
    return "\n".join(lines)


def model_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def build_ablation(
    eval_path: Path,
    template_path: Path | None,
    ungrounded_path: Path | None,
    extra: dict[str, Path],
    alerts_path: Path,
    kb: KnowledgeBase,
    reports_dir: Path,
    model: str,
) -> dict[str, Any]:
    records = load_records(eval_path)
    alerts = {a["alert_id"]: Alert.model_validate(a) for a in json.loads(alerts_path.read_text())}
    llm_name = records[0].llm.model if records and records[0].llm else "none"
    conditions: list[dict[str, Any]] = []
    missing: list[str] = []

    def add(key: str, label: str, shown: list[Shown]) -> None:
        conditions.append({"key": key, "label": label, "metrics": score(shown, alerts, kb)})

    if ungrounded_path is not None and ungrounded_path.exists():
        rows = load_ungrounded(ungrounded_path)
        add("ungrounded", "No ATT&CK grounding, no validator", ungrounded_shown(records, rows))
    else:
        missing.append("no-grounding condition (`ae ablation --llm ollama`)")
    add("first_attempt", "Grounding, no validator (first answer)", first_attempt_shown(records))
    add(
        "production",
        "**Grounding + validator + retry + template (production)**",
        production_shown(records),
    )
    if template_path is not None and template_path.exists():
        add("template", "Template only (no LLM)", template_shown(load_records(template_path)))
    else:
        missing.append("template-only baseline (`ae evaluate` writes it)")
    models = [llm_name]
    for name, path in extra.items():
        if path.exists():
            other = load_records(path)
            add(f"model:{name}", f"Production, `{name}`", production_shown(other))
            add(
                f"model_first:{name}",
                f"Grounding, no validator, `{name}`",
                first_attempt_shown(other),
            )
            models.append(name)
        else:
            missing.append(f"`{name}` (`ae ablation --extra-models {name}`)")
    labels = [alerts[r.alert_id].provenance.true_label for r in records if r.alert_id in alerts]
    n_true = sum(bool(LABEL_EXPECTED_TECHNIQUES.get(lab or "")) for lab in labels)
    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model,
        "n_alerts": len(records),
        "n_true_attacks": n_true,
        "llm_models": models,
        "conditions": conditions,
        "missing": missing,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"ablation_{model}.json").write_text(json.dumps(result, indent=2) + "\n")
    (reports_dir / f"ablation_{model}.md").write_text(ablation_markdown(result))
    return result
