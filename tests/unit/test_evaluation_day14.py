"""Day 14: evaluation run, ablations, human-rating packet and analysis, results summary."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any

from alert_explainer.explain.ablation import (
    build_ablation,
    load_ungrounded,
    run_ungrounded,
    ungrounded_messages,
    ungrounded_system_prompt,
)
from alert_explainer.explain.evaluate import load_records
from alert_explainer.explain.explainer import Explainer
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.human_rating import (
    BACKGROUND_Q,
    MANAGER_QUESTIONS,
    NON_TECHNICAL,
    build_packet,
    krippendorff_alpha_interval,
    run_ratings,
    spearman,
)
from alert_explainer.explain.llm import CachedClient, LLMInfo, Messages
from alert_explainer.explain.prompts import SYSTEM_PROMPT
from alert_explainer.explain.retrieve import TechniqueRef
from alert_explainer.explain.run import run_explain
from alert_explainer.results import END, START, write_summary
from tests.unit.explain_fixtures import REAL_VALUES, FakeLLM, _alert, make_kb, payload_from

KB = make_kb()


def _alerts() -> list[Any]:
    rows = [
        ("BruteForce", "SSH-Patator", 0.99),
        ("BruteForce", "BENIGN", 0.95),
        ("PortScan", "PortScan", 0.97),
        ("PortScan", "PortScan", 0.93),
        ("DoS", "DoS Hulk", 0.9),
        ("DDoS", "DDoS", 0.98),
    ]
    return [
        _alert(f, c, alert_id=f"a-{i:07d}", provenance={"row_id": i, "true_label": lab})
        for i, (f, lab, c) in enumerate(rows)
    ]


class UngroundedFake:
    """Answers without ATT&CK: right for PortScan, an invented ID for everything else."""

    def __init__(self) -> None:
        self.calls: list[Messages] = []

    def info(self) -> LLMInfo:
        return LLMInfo("fake", "ungrounded")

    def complete(self, messages: Messages, schema: dict[str, Any]) -> str:
        self.calls.append(messages)
        payload = payload_from(messages)
        tid, name = (
            ("T1046", "Network Service Discovery")
            if payload["family"] == "PortScan"
            else ("T9999", "Harmless Maintenance")
        )
        e = template_explanation(payload, [TechniqueRef(tid, name, (), "", (), (), "", "mapping")])
        return e.model_dump_json()


def _run(tmp_path: Path) -> tuple[Path, Path, Path]:
    alerts_path = tmp_path / "alerts.json"
    alerts_path.write_text(json.dumps([a.model_dump() for a in _alerts()]))
    out, rep = tmp_path / "out", tmp_path / "rep"
    run_explain(alerts_path, KB, FakeLLM(invent_ip_every=2), out, rep, "lgbm", n=6, tag="eval")
    run_explain(alerts_path, KB, None, out, rep, "lgbm", n=6, tag="eval_template")
    return alerts_path, out, rep


def test_ungrounded_prompt_removes_only_the_grounding() -> None:
    _, payload, _ = Explainer(KB, None).prepare(_alert("BruteForce"))
    system, user = (m["content"] for m in ungrounded_messages(payload))
    assert "<ALERT_DATA>" in user and "<REFERENCE_DATA>" not in user
    assert "allowed_techniques" not in user and "candidate_techniques" not in user
    assert "best fits this alert" in system and "one of allowed_techniques" not in system
    # everything else in the system prompt is unchanged
    removed = {line for line in SYSTEM_PROMPT.splitlines() if line not in system.splitlines()}
    assert len(removed) == 2 and all(r.startswith(("5. ", "- candidate_")) for r in removed)
    assert ungrounded_system_prompt() == system


def test_ablation_table(tmp_path: Path) -> None:
    alerts_path, out, rep = _run(tmp_path)
    records = load_records(out / "explanations_lgbm_eval.jsonl")
    fake = UngroundedFake()
    rows = run_ungrounded(records, fake, out / "ablation_ungrounded_lgbm.jsonl")
    assert len(rows) == 6 and len(load_ungrounded(out / "ablation_ungrounded_lgbm.jsonl")) == 6
    for m in fake.calls:  # the model never sees technique IDs from the mapping
        assert "T1110" not in m[1]["content"]
    result = build_ablation(
        out / "explanations_lgbm_eval.jsonl", out / "explanations_lgbm_eval_template.jsonl",
        out / "ablation_ungrounded_lgbm.jsonl", {"bigger:7b": out / "missing.jsonl"},
        alerts_path, KB, rep, "lgbm",
    )  # fmt: skip
    by = {c["key"]: c["metrics"] for c in result["conditions"]}
    assert result["n_true_attacks"] == 5
    ug = by["ungrounded"]
    assert ug["invented_technique_ids"] == 4  # everything but the two port scans
    assert ug["correct_technique_rate"] == 0.4  # 2 of 5 true attacks
    assert ug["shown_with_defect_rate"] > 0 and "technique" in ug["defects_by_check"]
    # every 2nd first answer invents an IP: half the first answers are defective, none shown
    assert by["first_attempt"]["shown_with_defect_rate"] == 0.5
    assert by["first_attempt"]["defects_by_check"] == {"indicators": 3}
    assert by["production"]["shown_with_defect_rate"] == 0.0
    assert by["production"]["correct_technique_rate"] == 1.0
    assert by["template"]["shown_with_defect_rate"] == 0.0 and by["template"]["llm_calls"] == 0
    assert any("bigger:7b" in m for m in result["missing"])
    md = (rep / "ablation_lgbm.md").read_text()
    assert "No ATT&CK grounding" in md and "Not run yet" in md


def test_cached_attempts_are_not_timed(tmp_path: Path) -> None:
    alerts_path = tmp_path / "alerts.json"
    alerts_path.write_text(json.dumps([a.model_dump() for a in _alerts()]))
    cache = tmp_path / "responses.jsonl"
    m1 = run_explain(
        alerts_path, KB, CachedClient(FakeLLM(), cache), tmp_path / "o", tmp_path / "r", "lgbm", n=3
    )["metrics"]
    assert m1["latency_s"]["llm_calls_replayed"] == 0 and m1["latency_s"]["llm_calls_timed"] == 3
    m2 = run_explain(
        alerts_path, KB, CachedClient(FakeLLM(), cache), tmp_path / "o", tmp_path / "r", "lgbm", n=3
    )["metrics"]
    assert m2["latency_s"]["llm_calls_replayed"] == 3 and m2["latency_s"]["llm_calls_timed"] == 0
    assert (
        m2["latency_s"]["llm_call_median"] is None and m2["latency_s"]["per_alert_median"] is None
    )


# --------------------------------------------------------------------------- human rating


def _write_csv(path: Path, key: dict[str, Any], ratings: list[tuple[str, dict[str, int]]]) -> None:
    clarity, useful = (q[0] for q in MANAGER_QUESTIONS.values())
    cols = ["Timestamp", BACKGROUND_Q]
    for it in key["manager"]:
        cols += [f"[{it['id']}] {clarity}", f"[{it['id']}] {useful}"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for background, by_source in ratings:
            row = ["2026/11/27 10:00:00", background]
            for it in key["manager"]:
                v = by_source[it["source"]]
                row += [str(v), str(v)]
            w.writerow(row)


def test_human_rating_packet_and_analysis(tmp_path: Path) -> None:
    _, out, rep = _run(tmp_path)
    records = load_records(out / "explanations_lgbm_eval.jsonl")
    docs = tmp_path / "docs"
    key = build_packet(records, docs, n_manager=6, n_pairs=2, n_analyst=3, seed=1)
    man = key["manager"]
    assert len(man) == 8 and [it["id"] for it in man] == [f"M{i:02d}" for i in range(1, 9)]
    assert sum(it["role"] == "pair" for it in man) == 2
    assert all(a["alert_id"] != b["alert_id"] for a, b in itertools.pairwise(man))
    assert len(key["analyst"]) == 3
    gs = (docs / "create_forms.gs").read_text()
    assert "function createManagerForm()" in gs and "[' + it.id + '] '" in gs
    for f in docs.iterdir():  # only tokens, never the synthetic identities
        assert not any(v in f.read_text() for v in REAL_VALUES), f
    assert "text" not in man[0]  # the key holds sources, not the texts raters saw

    csv_path = tmp_path / "manager.csv"
    _write_csv(
        csv_path,
        key,
        [
            (NON_TECHNICAL, {"llm": 5, "template": 3}),
            (NON_TECHNICAL, {"llm": 4, "template": 3}),
            ("Yes, in cyber security", {"llm": 2, "template": 2}),
        ],
    )
    r = run_ratings(docs / "key.json", csv_path, None, rep)
    nt = r["manager"]["non-technical raters"]
    assert r["manager"]["raters"] == 3 and nt["raters"] == 2
    llm_share = sum(it["source"] == "llm" and it["role"] == "shown" for it in man) / 6
    assert nt["clarity"]["shown_llm"]["mean"] == 4.5
    assert nt["clarity"]["pair_llm_mean"] == 4.5 and nt["clarity"]["pair_template_mean"] == 3.0
    assert nt["clarity"]["pairs_llm_better"] == 2 and 0 < llm_share <= 1
    assert r["manager"]["all raters"]["clarity"]["shown_llm"]["n"] == 3 * round(llm_share * 6)
    md = (rep / "human_ratings.md").read_text()
    assert "LLM vs template" in md and "| non-technical raters (2) | clarity | 2 |" in md


def test_agreement_and_correlation() -> None:
    assert krippendorff_alpha_interval([[1, 1], [3, 3], [5, 5]]) == 1.0
    assert krippendorff_alpha_interval([[1, 5], [5, 1]]) < 0
    assert krippendorff_alpha_interval([[4, 4], [4, 4]]) is None  # no variance: undefined
    assert krippendorff_alpha_interval([[3]]) is None
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert spearman([1, 2], [1, 2]) is None


# --------------------------------------------------------------------------- results summary


def test_results_summary(tmp_path: Path) -> None:
    rep = tmp_path / "reports"
    rep.mkdir()
    model = {"macro_f1": 0.97, "benign_fpr": 0.001, "latency": {"single_alert_median_ms": 0.5}}
    (rep / "model_comparison.json").write_text(
        json.dumps(
            {
                "lgbm": model,
                "mlp": {**model, "macro_f1": 0.93},
                "cross_day": {
                    "lgbm": {"thu_fri_detection": 0.6},
                    "mlp": {"thu_fri_detection": 0.4},
                },
            }
        )
    )
    (rep / "privacy_check.json").write_text(
        json.dumps({"alerts": 100, "identifiers_planted": 947, "alerts_with_a_leak": 0})
    )
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n\n{START}\nPLACEHOLDER\n{END}\n\nafter\n")
    rows = write_summary(rep, readme)
    assert any(r.metric.startswith("Macro-F1") and r.met for r in rows)
    clarity = next(r for r in rows if "clarity" in r.metric)
    assert clarity.met is None and clarity.result == "not measured yet"
    text = readme.read_text()
    assert "PLACEHOLDER" not in text and "| Detection |" in text and text.endswith("after\n")
    assert (rep / "results_summary.md").exists()
