"""Human rating of the explanations (blueprint §11.3; Day 14).

``uv run ae human-form`` builds the rating packet from an explanation run:

- **Manager form** (non-technical raters): 20 manager views as the system shows them, plus the
  template version of 5 of those alerts (one per family, shuffled in, not labelled), so the
  LLM can be compared with the deterministic fallback on the same alerts. Each item is rated
  1–5 for *clarity* and for *usefulness* (does it say what should happen next).
- **Analyst form** (optional, 1–2 technical raters): 10 analyst views next to the alert data
  they were written from, rated for evidence accuracy, usefulness of the investigation steps
  and whether the ATT&CK technique fits.

The forms are built by a Google Apps Script (``docs/human_rating/create_forms.gs``): paste it
into script.google.com and run it, and it creates both Google Forms. No account, e-mail or name
is collected. ``key.json`` maps each item ID to its alert and source; raters never see it.

``uv run ae human-ratings --manager-csv … [--analyst-csv …]`` reads the forms' CSV exports and
writes ``reports/human_ratings.{json,md}``: mean and spread per measure, per rater and per item,
the LLM vs template comparison on the paired alerts, agreement between raters (Krippendorff's
alpha, interval metric) and the correlation between Flesch score and rated clarity.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alert_explainer.explain.ablation import production_shown
from alert_explainer.explain.evaluate import copies_example, manager_text
from alert_explainer.explain.explainer import ExplanationRecord
from alert_explainer.explain.fallback import template_explanation
from alert_explainer.explain.readability import flesch_reading_ease
from alert_explainer.explain.retrieve import TechniqueRef
from alert_explainer.explain.schemas import Explanation
from alert_explainer.explain.validator import canonical_explanation

FORM_TITLE_MANAGER = "How clear are these security alert notes?"
FORM_TITLE_ANALYST = "Alert Explainer: analyst view review"
BACKGROUND_Q = "Do you work in IT or cyber security?"
BACKGROUND_CHOICES = ("No", "In IT, but not in security", "Yes, in cyber security")
NON_TECHNICAL = BACKGROUND_CHOICES[0]
COMMENT_Q = "Was anything confusing? (optional)"

# measure key → (question, low label, high label)
MANAGER_QUESTIONS: dict[str, tuple[str, str, str]] = {
    "clarity": ("How easy is this note to understand?", "Very hard", "Very easy"),
    "usefulness": ("Does it make clear what should happen next?", "Not at all", "Completely"),
}
ANALYST_QUESTIONS: dict[str, tuple[str, str, str]] = {
    "evidence": ("Is the evidence accurate and relevant to this alert?", "Not at all", "Fully"),
    "steps": ("Would these investigation steps help you triage it?", "Not at all", "Very much"),
}
TECHNIQUE_Q = "Does the ATT&CK technique fit this alert?"
TECHNIQUE_CHOICES = ("Yes", "No", "Unsure")
TARGET_CLARITY = 4.0

MANAGER_INTRO = (
    "Thank you for helping! This takes about 12 minutes.\n\n"
    "A computer system watches a company network for attacks. When it finds one, it writes a "
    "short note for a manager who does not work in IT. You will read 25 of these notes and rate "
    "each one on two questions. There are no right or wrong answers: we are testing the writing, "
    "not you.\n\n"
    "Names such as HOST_03, USER_11 or IP_07 stand for one of the company's computers, a staff "
    "member or a network address. The real names are hidden on purpose, for privacy.\n\n"
    "The alerts come from a public research dataset; no real company or person is involved. Your "
    "answers are anonymous (no name or e-mail is collected) and will be reported only as "
    "averages in a student research report. By submitting, you agree to that use."
)
ANALYST_INTRO = (
    "Thank you for reviewing. About 15 minutes.\n\n"
    "Each page shows the data the system had for one alert (CIC-IDS2017 flow, LightGBM "
    "detection, deterministic severity, SHAP top features with their benign percentiles) and "
    "the analyst view a local LLM (qwen2.5:3b-instruct) wrote from it. Identifiers are "
    "pseudonymised tokens. Please judge the analyst view against the data shown.\n\n"
    "Anonymous; reported only in aggregate in a student research report."
)


# --------------------------------------------------------------------------- packet


def manager_block(e: Explanation) -> str:
    m = e.manager
    return (
        f"{m.headline}\n\n"
        f"What happened: {m.what_happened}\n\n"
        f"Why it matters: {m.business_impact}\n\n"
        f"What to do: {m.recommended_action}\n\n"
        f"Severity: {m.severity_echo}"
    )


def alert_facts(payload: dict[str, Any]) -> str:
    feats = "\n".join(
        f"  {f['rank']}. {f['name']} = {f['value']}"
        + (f" ({f['compared_with_normal']})" if f.get("compared_with_normal") else "")
        for f in payload.get("top_features", [])
    )
    service = f" ({payload['dst_service']})" if payload.get("dst_service") else ""
    return (
        f"ALERT {payload.get('alert_id')} at {payload.get('timestamp')}\n"
        f"{payload.get('src_ip')} ({payload.get('src_host', '-')}) -> "
        f"{payload.get('dst_ip')} ({payload.get('dst_host', '-')}), port "
        f"{payload.get('dst_port')}/{payload.get('protocol')}{service}; affected asset: "
        f"{payload.get('affected_asset')}\n"
        f"Detected family: {payload.get('family')}, confidence {payload.get('confidence')}, "
        f"severity {payload.get('severity')}\n"
        f"Permitted techniques: {', '.join(payload.get('allowed_techniques', []))}\n"
        f"Top features:\n{feats}"
    )


def analyst_block(e: Explanation) -> str:
    a = e.analyst
    evidence = "\n".join(
        f"  - {ev.feature} = {ev.value:g}: {ev.why_it_matters}" for ev in a.evidence
    )
    steps = "\n".join(f"  {i}. {s}" for i, s in enumerate(a.investigation_steps, 1))
    return (
        f"Summary: {a.summary}\n\n"
        f"Technique: {a.technique_id} {a.technique_name}\n\n"
        f"Evidence:\n{evidence}\n\n"
        f"Investigation steps:\n{steps}\n\n"
        f"False-positive considerations: {a.false_positive_considerations}"
    )


def _template_for(r: ExplanationRecord) -> Explanation:
    refs = [
        TechniqueRef(t, name, (), "", (), (), "", "mapping")
        for t, name in r.technique_names.items()
        if t in r.payload.get("allowed_techniques", [])
    ]
    return template_explanation(r.payload, refs)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _shuffle_apart(items: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Shuffle so the two versions of a paired alert are never next to each other."""
    for _ in range(1000):
        rng.shuffle(items)
        if all(a["alert_id"] != b["alert_id"] for a, b in itertools.pairwise(items)):
            return items
    return items


def build_packet(
    records: Sequence[ExplanationRecord],
    out_dir: Path,
    n_manager: int = 20,
    n_pairs: int = 5,
    n_analyst: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)  # noqa: S311  # nosec B311 - item order, not security
    shown = production_shown(records[:n_manager])
    manager: list[dict[str, Any]] = []
    for s in shown:
        assert s.explanation is not None  # noqa: S101 - production always shows something
        e = s.explanation if s.fallback else canonical_explanation(s.explanation)
        text = manager_block(e)
        manager.append(
            {
                "alert_id": s.record.alert_id,
                "family": s.record.family,
                "severity": s.record.severity,
                "source": "template" if s.fallback else "llm",
                "role": "shown",
                "flesch": flesch_reading_ease(manager_text(e)),
                "copies_example": copies_example(e),
                "text": text,
                "sha": _digest(text),
            }
        )
    # Template twins: one LLM-shown alert per family (in a seeded random order), up to n_pairs.
    by_family: dict[str, list[ExplanationRecord]] = defaultdict(list)
    for s in shown:
        if not s.fallback:
            by_family[s.record.family].append(s.record)
    families = sorted(by_family)
    rng.shuffle(families)
    for fam in families[:n_pairs]:
        r = rng.choice(by_family[fam])
        e = _template_for(r)
        text = manager_block(e)
        manager.append(
            {
                "alert_id": r.alert_id,
                "family": r.family,
                "severity": r.severity,
                "source": "template",
                "role": "pair",
                "flesch": flesch_reading_ease(manager_text(e)),
                "copies_example": copies_example(e),
                "text": text,
                "sha": _digest(text),
            }
        )
    manager = _shuffle_apart(manager, rng)
    for i, item in enumerate(manager, 1):
        item["id"] = f"M{i:02d}"

    analyst: list[dict[str, Any]] = []
    llm_records = [s for s in shown if not s.fallback]
    queues: dict[str, list[Any]] = defaultdict(list)
    for s in llm_records:
        queues[s.record.family].append(s)
    while len(analyst) < n_analyst and any(queues.values()):
        for fam in sorted(queues):
            if queues[fam] and len(analyst) < n_analyst:
                s = queues[fam].pop(0)
                assert s.explanation is not None  # noqa: S101
                e = canonical_explanation(s.explanation)
                text = alert_facts(s.record.payload) + "\n\n— ANALYST VIEW —\n\n" + analyst_block(e)
                analyst.append(
                    {
                        "id": f"A{len(analyst) + 1:02d}",
                        "alert_id": s.record.alert_id,
                        "family": s.record.family,
                        "technique_id": e.analyst.technique_id,
                        "text": text,
                        "sha": _digest(text),
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    llm = records[0].llm.model if records and records[0].llm else "none"
    key = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "llm": llm,
        "prompt_hash": records[0].prompt_hash if records else None,
        "manager": [{k: v for k, v in it.items() if k != "text"} for it in manager],
        "analyst": [{k: v for k, v in it.items() if k != "text"} for it in analyst],
    }
    (out_dir / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    (out_dir / "items_manager.md").write_text(
        f"# Manager rating items ({len(manager)})\n\nWhat raters see, in form order. Generated by "
        "`uv run ae human-form`; sources are in `key.json` (not shown to raters).\n\n"
        + "\n\n".join(f"## {it['id']}\n\n```text\n{it['text']}\n```" for it in manager)
        + "\n"
    )
    (out_dir / "items_analyst.md").write_text(
        f"# Analyst rating items ({len(analyst)})\n\nGenerated by `uv run ae human-form`.\n\n"
        + "\n\n".join(f"## {it['id']}\n\n```text\n{it['text']}\n```" for it in analyst)
        + "\n"
    )
    (out_dir / "create_forms.gs").write_text(apps_script(manager, analyst))
    return key


def apps_script(manager: Sequence[dict[str, Any]], analyst: Sequence[dict[str, Any]]) -> str:
    data = {
        "managerTitle": FORM_TITLE_MANAGER,
        "managerIntro": MANAGER_INTRO,
        "analystTitle": FORM_TITLE_ANALYST,
        "analystIntro": ANALYST_INTRO,
        "background": {"q": BACKGROUND_Q, "choices": list(BACKGROUND_CHOICES)},
        "comment": COMMENT_Q,
        "managerQuestions": [list(v) for v in MANAGER_QUESTIONS.values()],
        "analystQuestions": [list(v) for v in ANALYST_QUESTIONS.values()],
        "technique": {"q": TECHNIQUE_Q, "choices": list(TECHNIQUE_CHOICES)},
        "manager": [{"id": it["id"], "text": it["text"]} for it in manager],
        "analyst": [{"id": it["id"], "text": it["text"]} for it in analyst],
    }
    return (
        "// Generated by `uv run ae human-form` - do not edit by hand.\n"
        "// 1. Open https://script.google.com, New project, paste this whole file over the code.\n"
        "// 2. Run createManagerForm (allow access to Google Forms when asked).\n"
        "// 3. Optional: run createAnalystForm for 1-2 technical reviewers.\n"
        "// The links are printed in the Execution log. Share the *published* (viewform) link.\n\n"
        f"const DATA = {json.dumps(data, indent=1, ensure_ascii=False)};\n"
        + r"""
function addScale_(form, id, q) {
  form.addScaleItem()
    .setTitle('[' + id + '] ' + q[0])
    .setBounds(1, 5)
    .setLabels(q[1], q[2])
    .setRequired(true);
}

function newForm_(title, intro) {
  const form = FormApp.create(title);
  form.setDescription(intro)
    .setProgressBar(true)
    .setShuffleQuestions(false)
    .setAllowResponseEdits(false)
    .setShowLinkToRespondAgain(false)
    .setConfirmationMessage('Thank you! Your answers have been recorded.');
  form.addMultipleChoiceItem()
    .setTitle(DATA.background.q)
    .setChoiceValues(DATA.background.choices)
    .setRequired(true);
  return form;
}

function finish_(form) {
  form.addPageBreakItem().setTitle('Last question');
  form.addParagraphTextItem().setTitle(DATA.comment);
  Logger.log('Share with raters: ' + form.getPublishedUrl());
  Logger.log('Edit link (keep private): ' + form.getEditUrl());
  Logger.log('Check Settings > Responses > Collect email addresses = Do not collect.');
}

function createManagerForm() {
  const form = newForm_(DATA.managerTitle, DATA.managerIntro);
  const n = DATA.manager.length;
  DATA.manager.forEach(function (it, i) {
    form.addPageBreakItem().setTitle('Note ' + (i + 1) + ' of ' + n).setHelpText(it.text);
    DATA.managerQuestions.forEach(function (q) { addScale_(form, it.id, q); });
  });
  finish_(form);
}

function createAnalystForm() {
  const form = newForm_(DATA.analystTitle, DATA.analystIntro);
  const n = DATA.analyst.length;
  DATA.analyst.forEach(function (it, i) {
    form.addPageBreakItem().setTitle('Alert ' + (i + 1) + ' of ' + n).setHelpText(it.text);
    DATA.analystQuestions.forEach(function (q) { addScale_(form, it.id, q); });
    form.addMultipleChoiceItem()
      .setTitle('[' + it.id + '] ' + DATA.technique.q)
      .setChoiceValues(DATA.technique.choices)
      .setRequired(true);
  });
  finish_(form);
}
"""
    )


# --------------------------------------------------------------------------- analysis

_COLUMN = re.compile(r"^\[(?P<id>[MA]\d{2})\]\s*(?P<q>.+?)\s*$")


def read_form_csv(
    path: Path, questions: dict[str, tuple[str, str, str]], choice_q: str | None = None
) -> list[dict[str, Any]]:
    """One dict per response: background, ratings {(item_id, measure): value}, choices, comment."""
    by_text = {q[0]: k for k, q in questions.items()}
    out = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for i, row in enumerate(csv.DictReader(fh), 1):
            resp: dict[str, Any] = {
                "rater": f"R{i:02d}",
                "background": (row.get(BACKGROUND_Q) or "").strip(),
                "ratings": {},
                "choices": {},
                "comment": (row.get(COMMENT_Q) or "").strip(),
            }
            for col, value in row.items():
                m = _COLUMN.match(col or "")
                if not m or value is None or not value.strip():
                    continue
                q = m["q"]
                if q in by_text:
                    resp["ratings"][(m["id"], by_text[q])] = float(value)
                elif choice_q is not None and q == choice_q:
                    resp["choices"][m["id"]] = value.strip()
            out.append(resp)
    return out


def krippendorff_alpha_interval(units: Sequence[Sequence[float]]) -> float | None:
    """Krippendorff's alpha (interval metric) over units with ≥ 2 ratings each."""
    units = [list(u) for u in units if len(u) >= 2]
    values = [v for u in units for v in u]
    n = len(values)
    if n < 2:
        return None
    d_o = (
        sum(
            sum((a - b) ** 2 for i, a in enumerate(u) for j, b in enumerate(u) if i != j)
            / (len(u) - 1)
            for u in units
        )
        / n
    )
    d_e = sum((a - b) ** 2 for i, a in enumerate(values) for j, b in enumerate(values) if i != j)
    d_e /= n * (n - 1)
    if d_e == 0:
        return None  # every rating identical: agreement is undefined, not perfect
    return round(1 - d_o / d_e, 3)


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    try:
        return round(statistics.correlation(rx, ry), 3)
    except statistics.StatisticsError:
        return None


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "sd": round(statistics.stdev(values), 2) if len(values) > 1 else None,
        "median": statistics.median(values),
        "share_4_or_5": round(sum(v >= 4 for v in values) / len(values), 3),
    }


def _values(
    pool: Sequence[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    measure: str,
    role: str | None = None,
    source: str | None = None,
) -> list[float]:
    return [
        v
        for r in pool
        for (iid, mm), v in r["ratings"].items()
        if mm == measure
        and iid in items
        and (role is None or items[iid]["role"] == role)
        and (source is None or items[iid]["source"] == source)
    ]


def analyse_manager(responses: list[dict[str, Any]], key: dict[str, Any]) -> dict[str, Any]:
    items = {it["id"]: it for it in key["manager"]}
    pools = {
        "all raters": responses,
        "non-technical raters": [r for r in responses if r["background"] == NON_TECHNICAL],
    }
    out: dict[str, Any] = {"raters": len(responses), "background": {}}
    for r in responses:
        out["background"][r["background"] or "(blank)"] = (
            out["background"].get(r["background"] or "(blank)", 0) + 1
        )
    for pool_name, pool in pools.items():
        res: dict[str, Any] = {"raters": len(pool)}
        for measure in MANAGER_QUESTIONS:
            shown_vals = _values(pool, items, measure, role="shown")
            shown_llm = _values(pool, items, measure, role="shown", source="llm")
            per_item: dict[str, list[float]] = defaultdict(list)
            for r in pool:
                for (iid, mm), v in r["ratings"].items():
                    if mm == measure and iid in items:
                        per_item[iid].append(v)
            shown_ids = [i for i, it in items.items() if it["role"] == "shown"]
            rater_means = [
                round(statistics.fmean(vs), 2)
                for r in pool
                if (
                    vs := [
                        v
                        for (iid, mm), v in r["ratings"].items()
                        if mm == measure and items.get(iid, {}).get("role") == "shown"
                    ]
                )
            ]
            # Paired: the same alert's LLM-shown version vs its template twin.
            pairs = []
            for it in items.values():
                if it["role"] != "pair":
                    continue
                twin = next(
                    (
                        j
                        for j in items.values()
                        if j["alert_id"] == it["alert_id"] and j["role"] == "shown"
                    ),
                    None,
                )
                if twin is None or not per_item.get(it["id"]) or not per_item.get(twin["id"]):
                    continue
                pairs.append(
                    {
                        "alert_id": it["alert_id"],
                        "family": it["family"],
                        "llm_mean": round(statistics.fmean(per_item[twin["id"]]), 2),
                        "template_mean": round(statistics.fmean(per_item[it["id"]]), 2),
                    }
                )
            item_means = {
                i: round(statistics.fmean(per_item[i]), 2) for i in shown_ids if per_item.get(i)
            }
            lowest = sorted(item_means.items(), key=lambda kv: kv[1])[:3]
            flesch_pairs = [
                (items[i]["flesch"], m) for i, m in item_means.items() if items[i].get("flesch")
            ]
            res[measure] = {
                "shown": _summary(shown_vals),
                "shown_llm": _summary(shown_llm),
                "rater_means": rater_means,
                "item_means": item_means,
                "lowest_items": [
                    {
                        "id": i,
                        "mean": m,
                        **{k: items[i][k] for k in ("alert_id", "family", "source")},
                    }
                    for i, m in lowest
                ],
                "pairs": pairs,
                "pair_llm_mean": round(statistics.fmean(p["llm_mean"] for p in pairs), 2)
                if pairs
                else None,
                "pair_template_mean": round(statistics.fmean(p["template_mean"] for p in pairs), 2)
                if pairs
                else None,
                "pairs_llm_better": sum(p["llm_mean"] > p["template_mean"] for p in pairs),
                "krippendorff_alpha_interval": krippendorff_alpha_interval(
                    [per_item[i] for i in shown_ids if i in per_item]
                ),
                # LLM notes that reuse a sentence of the prompt's style example vs those that do not
                "by_copies_example": {
                    str(flag): _summary(
                        [
                            m
                            for i, m in item_means.items()
                            if items[i]["source"] == "llm"
                            and items[i].get("copies_example") is flag
                        ]
                    )
                    for flag in (True, False)
                },
                "spearman_flesch_vs_rating": spearman(
                    [f for f, _ in flesch_pairs], [m for _, m in flesch_pairs]
                ),
            }
        out[pool_name] = res
    out["comments"] = [r["comment"] for r in responses if r["comment"]]
    return out


def analyse_analyst(responses: list[dict[str, Any]], key: dict[str, Any]) -> dict[str, Any]:
    ids = {it["id"] for it in key["analyst"]}
    res: dict[str, Any] = {"raters": len(responses)}
    for measure in ANALYST_QUESTIONS:
        res[measure] = _summary(
            [
                v
                for r in responses
                for (iid, mm), v in r["ratings"].items()
                if mm == measure and iid in ids
            ]
        )
    choices = [c for r in responses for iid, c in r["choices"].items() if iid in ids]
    res["technique_fits"] = {c: choices.count(c) for c in TECHNIQUE_CHOICES}
    res["comments"] = [r["comment"] for r in responses if r["comment"]]
    return res


def _f(v: Any) -> str:
    return "–" if v is None else str(v)


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v:.0%}"


def ratings_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Human ratings of the explanations",
        "",
        f"Generated by `uv run ae human-ratings` at {result['generated_at']}. Model "
        f"`{result['llm']}`; items and sources in `docs/human_rating/key.json`. Ratings 1–5. "
        f"Target (blueprint §2): manager-view clarity ≥ {TARGET_CLARITY} from non-technical "
        "raters.",
        "",
    ]
    man = result.get("manager")
    if man:
        lines += [
            "## Manager view",
            "",
            f"Responses: {man['raters']} ("
            + ", ".join(f"{k}: {v}" for k, v in man["background"].items())
            + ").",
            "",
            "| Raters | Measure | n ratings | Mean | SD | Median | Rated 4–5 | Rater means | "
            "Krippendorff α | Spearman(Flesch, rating) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for pool in ("non-technical raters", "all raters"):
            p = man[pool]
            for measure in MANAGER_QUESTIONS:
                m = p[measure]
                s = m["shown"]
                lines.append(
                    f"| {pool} ({p['raters']}) | {measure} | {s.get('n', 0)} | {_f(s.get('mean'))} | "
                    f"{_f(s.get('sd'))} | {_f(s.get('median'))} | "
                    f"{_pct(s.get('share_4_or_5'))} | "
                    f"{', '.join(map(str, m['rater_means'])) or '–'} | "
                    f"{_f(m['krippendorff_alpha_interval'])} | {_f(m['spearman_flesch_vs_rating'])} |"
                )
        p = (
            man["non-technical raters"]
            if man["non-technical raters"]["raters"]
            else man["all raters"]
        )
        lines += [
            "",
            "### LLM vs template on the same alerts",
            "",
            "| Raters | Measure | Alerts | LLM mean | Template mean | LLM rated higher |",
            "|---|---|---|---|---|---|",
        ]
        for pool in ("non-technical raters", "all raters"):
            for measure in MANAGER_QUESTIONS:
                m = man[pool][measure]
                lines.append(
                    f"| {pool} ({man[pool]['raters']}) | {measure} | {len(m['pairs'])} | "
                    f"{_f(m['pair_llm_mean'])} | {_f(m['pair_template_mean'])} | "
                    f"{m['pairs_llm_better']} of {len(m['pairs'])} |"
                )
        lines += [
            "",
            "### LLM notes that reuse the prompt's style example (item means)",
            "",
            "| Raters | Measure | Reuse: items, mean | No reuse: items, mean |",
            "|---|---|---|---|",
        ]
        for pool in ("non-technical raters", "all raters"):
            for measure in MANAGER_QUESTIONS:
                b = man[pool][measure].get("by_copies_example", {})
                yes, no = b.get("True", {}), b.get("False", {})
                lines.append(
                    f"| {pool} ({man[pool]['raters']}) | {measure} | {yes.get('n', 0)}, "
                    f"{_f(yes.get('mean'))} | {no.get('n', 0)}, {_f(no.get('mean'))} |"
                )
        lines += ["", "### Lowest-rated shown items (clarity)", ""]
        lines += [
            f"- {it['id']} ({it['family']}, {it['source']}, alert {it['alert_id']}): {it['mean']}"
            for it in p["clarity"]["lowest_items"]
        ] or ["- none"]
        if man["comments"]:
            lines += ["", "### Comments", "", *[f"> {c}" for c in man["comments"]]]
    ana = result.get("analyst")
    if ana:
        lines += [
            "",
            "## Analyst view",
            "",
            f"Responses: {ana['raters']}.",
            "",
            "| Measure | n | Mean | SD | Rated 4–5 |",
            "|---|---|---|---|---|",
        ]
        for measure in ANALYST_QUESTIONS:
            s = ana[measure]
            lines.append(
                f"| {measure} | {s.get('n', 0)} | {_f(s.get('mean'))} | {_f(s.get('sd'))} | "
                f"{_pct(s.get('share_4_or_5'))} |"
            )
        tf = ana["technique_fits"]
        lines += ["", "Technique fits: " + ", ".join(f"{k} {v}" for k, v in tf.items()) + "."]
        if ana["comments"]:
            lines += ["", "### Comments", "", *[f"> {c}" for c in ana["comments"]]]
    lines.append("")
    return "\n".join(lines)


def run_ratings(
    key_path: Path, manager_csv: Path | None, analyst_csv: Path | None, reports_dir: Path
) -> dict[str, Any]:
    key = json.loads(key_path.read_text())
    result: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "llm": key.get("llm"),
        "target_clarity": TARGET_CLARITY,
    }
    if manager_csv is not None:
        result["manager"] = analyse_manager(read_form_csv(manager_csv, MANAGER_QUESTIONS), key)
    if analyst_csv is not None:
        result["analyst"] = analyse_analyst(
            read_form_csv(analyst_csv, ANALYST_QUESTIONS, TECHNIQUE_Q), key
        )
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "human_ratings.json").write_text(json.dumps(result, indent=2) + "\n")
    (reports_dir / "human_ratings.md").write_text(ratings_markdown(result))
    return result
