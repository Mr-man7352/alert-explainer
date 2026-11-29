"""The blueprint §2 success criteria, filled from the reports (Day 14). ``uv run ae results-summary``.

Reads only ``reports/*.json``; nothing is re-computed, so every number points to the report and
the command that produced it. Writes ``reports/results_summary.md`` and, with ``--readme``,
rewrites the block between the ``results-summary`` markers in ``README.md``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

START, END = "<!-- results-summary:start -->", "<!-- results-summary:end -->"


@dataclass(frozen=True)
class Row:
    area: str
    metric: str
    target: str
    result: str
    met: bool | None  # None: no target, or not measured yet
    source: str


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _pct(x: float | None, digits: int = 0) -> str:
    return "not measured yet" if x is None else f"{x:.{digits}%}"


def _get(d: dict[str, Any] | None, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def collect(reports: Path, model: str = "lgbm") -> list[Row]:
    rows: list[Row] = []
    comp = _load(reports / "model_comparison.json")
    etl = _load(reports / "etl_stats.json")
    ev_name = f"explanation_metrics_{model}_eval.json"
    ev = _load(reports / ev_name)
    if ev is None:  # before the Day 14 run: the Day 9 sample
        ev_name = f"explanation_metrics_{model}.json"
        ev = _load(reports / ev_name)
    abl = _load(reports / f"ablation_{model}.json")
    hr = _load(reports / "human_ratings.json")
    inj_w = _load(reports / "injection_worst_case.json")
    inj_l = _load(reports / "injection_results.json")
    priv = _load(reports / "privacy_check.json")

    lg, ml = _get(comp, "lgbm"), _get(comp, "mlp")
    cross = _get(comp, "cross_day") or {}
    if lg and ml and cross:
        rows += [
            Row("Detection", "Macro-F1 across attack families (LightGBM)", "≥ 0.90",
                f"{lg['macro_f1']:.3f}", lg["macro_f1"] >= 0.90, "model_comparison.json"),
            Row("Detection", "BENIGN false-positive rate at the chosen threshold", "≤ 1%",
                f"{lg['benign_fpr']:.3%} (MLP {ml['benign_fpr']:.3%})", lg["benign_fpr"] <= 0.01,
                "model_comparison.json"),
            Row("Detection", "PyTorch MLP vs LightGBM (macro-F1)", "report both",
                f"MLP {ml['macro_f1']:.3f} vs LightGBM {lg['macro_f1']:.3f}", None,
                "model_comparison.json"),
            Row("Detection", "Cross-day: unseen Thu–Fri attacks detected",
                "report (robustness)",
                f"LightGBM {cross['lgbm']['thu_fri_detection']:.1%}, "
                f"MLP {cross['mlp']['thu_fri_detection']:.1%}", None,
                "model_comparison.json"),
        ]  # fmt: skip
    if etl:
        rows.append(
            Row("Data", "Rows after cleaning and de-duplication", "report",
                f"{etl['totals']['rows_final']:,} of {etl['totals']['rows_read']:,} read", None,
                "etl_stats.json")
        )  # fmt: skip
    if ev:
        n = ev["n_alerts"]
        f, v, t = ev["faithfulness"], ev["validator"], ev["technique"]
        r = ev["readability"]["all_shown"]
        raw_clean = f["outputs_with_only_known_indicators"]
        rows += [
            Row("Explanation", f"Faithfulness: shown explanations whose every indicator exists in the input (n = {n})",
                "≥ 95% after validation", _pct(v["shown_pass_rate"]),
                v["shown_pass_rate"] is not None and v["shown_pass_rate"] >= 0.95, ev_name),
            Row("Explanation", "Faithfulness of the raw LLM answers, before validation",
                "report", f"{_pct(raw_clean)} of answers; indicator precision "
                f"{_pct(f['indicator_precision'], 1)}", None, ev_name),
            Row("Explanation", "Validator pass, first attempt / template fallback", "report",
                f"{_pct(v['first_attempt_pass_rate'])} / {_pct(ev['fallback_rate'])}", None, ev_name),
            Row("Explanation", f"Correct ATT&CK technique (true attacks, n = {t['n_true_attacks']})",
                "≥ 90%", _pct(t["correct_rate_shown"]),
                t["correct_rate_shown"] is not None and t["correct_rate_shown"] >= 0.90, ev_name),
            Row("Explanation", "Manager view Flesch Reading Ease, median", "≥ 60",
                f"{r['flesch_median']} ({_pct(r['share_plain_english'])} of views ≥ 60)",
                r["flesch_median"] is not None and r["flesch_median"] >= 60, ev_name),
        ]  # fmt: skip
    mgr = _get(hr, "manager")
    pool: dict[str, Any] = {}
    if mgr:
        pool = (
            mgr["non-technical raters"]
            if mgr["non-technical raters"]["raters"]
            else mgr["all raters"]
        )
    clarity = _get(pool, "clarity", "shown")
    everyone = _get(mgr, "all raters", "clarity", "shown") or {}
    if clarity and clarity.get("n"):
        rows.append(
            Row("Explanation", "Human clarity rating, manager view (1–5)", "≥ 4.0 (non-technical raters)",
                f"{clarity['mean']} (SD {clarity['sd']}) from {pool['raters']} non-technical "
                f"rater(s); {everyone['mean']} from all {mgr['all raters']['raters']}; usefulness "
                f"{pool['usefulness']['shown'].get('mean')} / {mgr['all raters']['usefulness']['shown'].get('mean')}",
                clarity["mean"] >= 4.0, "human_ratings.json")
        )  # fmt: skip
    else:
        rows.append(
            Row("Explanation", "Human clarity rating, manager view", "≥ 4.0 / 5",
                "not measured yet", None, "human_ratings.json")
        )  # fmt: skip
    if abl:
        by = {c["key"]: c["metrics"] for c in abl["conditions"]}
        ug, fa = by.get("ungrounded"), by.get("first_attempt")
        if ug and fa:
            rows.append(
                Row("Ablation", "ATT&CK grounding: correct technique without → with (raw answers)",
                    "report", f"{_pct(ug['correct_technique_rate'])} → {_pct(fa['correct_technique_rate'])}; "
                    f"invented IDs {ug['invented_technique_ids']} → {fa['invented_technique_ids']}",
                    None, f"ablation_{model}.json")
            )  # fmt: skip
        if fa and by.get("production"):
            rows.append(
                Row("Ablation", "Validator: shown with a defect without → with", "report",
                    f"{_pct(fa['shown_with_defect_rate'])} → {_pct(by['production']['shown_with_defect_rate'])}",
                    None, f"ablation_{model}.json")
            )  # fmt: skip
    for name, inj in (("worst-case model", inj_w), ("local model", inj_l)):
        c = _get(inj, "summary", "conditions")
        if c:
            full, none = c["full"], c["none"]
            rows.append(
                Row("Security", f"Prompt-injection attacks that succeed, {name} (before → after guardrails)",
                    "0 of N after", f"{none['successes']}/{none['attacks']} → {full['successes']}/{full['attacks']}",
                    full["successes"] == 0, "injection_worst_case.json" if inj is inj_w else "injection_results.json")
            )  # fmt: skip
    if priv:
        rows.append(
            Row("Privacy", f"Alerts whose LLM messages contain an identifier ({priv['alerts']} alerts, "
                f"{priv['identifiers_planted']} planted)", "0",
                str(priv["alerts_with_a_leak"]), priv["alerts_with_a_leak"] == 0, "privacy_check.json")
        )  # fmt: skip
    if lg and ev:
        lat = ev["latency_s"]
        rows.append(
            Row("Engineering", "Median latency: detection per alert / LLM call", "report",
                f"{lg['latency']['single_alert_median_ms']:.2f} ms / "
                + (f"{lat['llm_call_median']:.1f} s" if lat["llm_call_median"] else "–"),
                None, f"model_comparison.json, {ev_name}")
        )  # fmt: skip
    return rows


def _mark(met: bool | None) -> str:
    return "–" if met is None else ("✅" if met else "❌")


def table(rows: list[Row]) -> str:
    lines = [
        "| Area | Metric | Target | Result | Met | Report |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.area} | {r.metric} | {r.target} | {r.result} | {_mark(r.met)} | `reports/{r.source}` |"
        for r in rows
    ]
    return "\n".join(lines)


def write_summary(reports: Path, readme: Path | None = None, model: str = "lgbm") -> list[Row]:
    rows = collect(reports, model)
    body = table(rows)
    (reports / "results_summary.md").write_text(
        "# Results against the success criteria (blueprint §2)\n\n"
        "Generated by `uv run ae results-summary` from the JSON reports; every row names its "
        "report.\n\n" + body + "\n"
    )
    if readme is not None:
        text = readme.read_text()
        if START not in text or END not in text:
            raise SystemExit(f"{readme} has no {START} … {END} block")
        text = re.sub(
            re.escape(START) + r".*?" + re.escape(END),
            lambda _: f"{START}\n{body}\n{END}",
            text,
            flags=re.DOTALL,
        )
        readme.write_text(text)
    return rows
