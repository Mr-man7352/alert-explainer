# Alert Explainer

**LLM explanations for network intrusion detection, built secure by design.**

An ML detector flags attacks in network-flow data (CIC-IDS2017). Each alert is then explained in plain
English at two levels: a short **manager view** (what happened, how serious, what to do) and a detailed
**analyst view** (evidence, MITRE ATT&CK technique, investigation steps). Identities are pseudonymised
before the LLM sees them, the API is authenticated and role-based, every action is audit-logged, and a
prompt-injection suite runs in CI.

> **Status (1 Dec 2026):** all 17 build days done. Detection (LightGBM and a PyTorch MLP), grounded
> two-level LLM explanations behind an output validator, pseudonymisation with an encrypted vault,
> an authenticated, role-based and audit-logged API and dashboard, a prompt-injection suite in CI,
> the full evaluation with ablations and a human-rating study (Day 14), a DPIA and STRIDE threat
> model (Day 15), and a **4-page ACL-style report, [`docs/report.pdf`](docs/report.pdf) (Day 16)**.
> The human clarity target (≥ 4.0) was not met (3.67 from 3 raters); the reason is in the Day 14
> results. The results against the success criteria are in [Results at a glance](#results-at-a-glance);
> the build log is `docs/devlog.md`.

## Design principles

1. **The ML model detects; the LLM only explains.** Family, confidence and severity come from
   deterministic code; the LLM cannot change them.
2. **The LLM is an untrusted component.** Its input contains attacker-controlled text, so its output is
   validated before anyone sees it, and it has no tools or write access.
3. **Data minimisation first.** The LLM receives only the fields it needs, with identities pseudonymised.
4. **Local by default.** An open-weights model via Ollama, so security logs never leave the machine.
5. **Every claim is measured.** Detection, faithfulness, readability and injection robustness all have numbers.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (training)"]
    A[CIC-IDS2017 CSVs<br/>TrafficLabelling] --> B[Polars ETL<br/>clean, de-duplicate, 7 families]
    B --> C[(Parquet)]
    C --> D[LightGBM]
    C --> E[PyTorch MLP]
    D & E --> F[models/ + metrics + model cards]
  end
  subgraph Online["Online (FastAPI service)"]
    G[Flow records + synthetic inventory] --> H[Detector<br/>calibrated score + threshold]
    H --> I[Alert builder<br/>deterministic severity, SHAP / IG top features]
    I --> J[Pseudonymiser<br/>Presidio + deny-lists + regex net]
    J --> K[ATT&CK retrieval<br/>mapping table + MiniLM fallback]
    K --> L[Local LLM<br/>Ollama, JSON-schema output]
    L --> M{Validator<br/>11 checks}
    M -->|pass| N[(PostgreSQL<br/>alerts, explanations: tokens only)]
    M -->|fail: retry once, then| O[Template explanation]
    O --> N
    J --> VA[(Vault<br/>Fernet-encrypted)]
  end
  N --> P[REST API<br/>OAuth2 + JWT, 3 roles, rate limits]
  P --> Q[Streamlit dashboard]
  P --> R[(Audit log<br/>append-only, hash-chained)]
```

For one alert: the detector scores the flow; deterministic code sets family, confidence and
severity; identities become tokens (`HOST_03`) and the real values go to the vault; the mapped
ATT&CK techniques are retrieved; the LLM gets the pseudonymised alert and the ATT&CK text in
delimited "data" blocks and must return JSON; the validator checks it against the alert (one retry
with the failures as feedback, then the template). The user's role decides the view, and only an
analyst can reveal identities, audit-logged. Security design: [`docs/threat_model.md`](docs/threat_model.md);
privacy: [`docs/DPIA.md`](docs/DPIA.md).

## Quick start (macOS)

```bash
# one-off tools
brew install uv libomp          # libomp is needed by LightGBM on macOS (see Troubleshooting)
# Docker Desktop: https://www.docker.com/products/docker-desktop/

make setup                      # uv sync + pre-commit hooks
make test                       # should pass with no data downloaded
make demo                       # whole pipeline on small synthetic data (data/demo/)

cp .env.example .env            # then edit the placeholders
make db-up                      # PostgreSQL 16 on localhost

# real data: download GeneratedLabelledFlows.zip (TrafficLabelling CSVs) from
# https://www.unb.ca/cic/datasets/ids-2017.html, then
scripts/get_data.sh ~/Downloads/GeneratedLabelledFlows.zip
make bench-mlp                  # which PyTorch device is faster here (CPU or Apple MPS)?
make pipeline                   # ETL → splits → LightGBM → MLP → cross-day → comparison
make alerts                     # Days 6–7: inventory, 100 alerts, ATT&CK KB, retrieval check

# Days 8–9: local LLM (https://ollama.com), then
ollama pull qwen2.5:7b-instruct # or a 3–4B model on a Mac with 8 GB RAM; set OLLAMA_MODEL in .env
make explain                    # 20 alerts explained, validated, metrics written
make explain-template           # the template-only baseline for comparison

# Day 10: privacy check (no LLM needed): plants identifiers in every alert's log text and checks
# that none reaches the LLM messages
make privacy-check

# Day 11: the API (fill JWT_SECRET, FERNET_KEY, APP_DB_PASSWORD in .env first)
make up                                                    # db + migrations + api in Docker
docker compose exec api ae create-user --username alice --role analyst
open http://127.0.0.1:8000/docs                            # try it: Authorize, then the endpoints
# or without Docker: make db-up && make migrate && uv run ae create-user ... && make api

# Day 12: prompt-injection suite
make injection          # worst-case model, no LLM, seconds (what CI runs on every push)
make injection-live     # the local model: ~130 calls, ~2 h on an M-series Mac; resumable
make security           # Bandit + pip-audit, as in CI

# Day 13: the dashboard (set AE_DEMO_PASSWORD in .env for the demo users)
docker compose up -d --build                               # db, migrate, seed, api, ui
open http://localhost:8501                                 # sign in as viewer, analyst or admin
# or without Docker: make seed-demo && make api (one terminal) && make ui (another)

# Day 14: evaluation (needs `ollama serve`; both runs are cached, so they resume if interrupted)
make evaluate           # all 100 alerts through the production pipeline + template baseline
make ablation           # no-grounding condition + reports/ablation_lgbm.md
make ablation EXTRA_MODELS=qwen2.5:7b-instruct   # optional: a larger model (16 GB+ RAM)
make human-form         # docs/human_rating/create_forms.gs: builds the rating forms in Google Forms
make human-ratings MANAGER_CSV=~/Downloads/manager.csv ANALYST_CSV=~/Downloads/analyst.csv
make results-summary    # the success-criteria table below, from reports/*.json

# Day 16: the 4-page report (needs pdflatex + bibtex, e.g. `brew install --cask mactex-no-gui`)
make report             # docs/report/report.tex -> docs/report.pdf
```

| Command | Output |
|---|---|
| `uv run ae etl` | `data/processed/flows.parquet`, `schema.json`, `reports/etl_stats.json`, `docs/data_card.md` |
| `uv run ae split` | `data/processed/splits.parquet`, `reports/splits_summary.json` |
| `uv run ae train-lgbm` | `models/lgbm/`, `reports/lgbm_metrics.json`, `reports/figures/lgbm_*.png` |
| `uv run ae train-lgbm --grid quick` | One config instead of eight (fast check) |
| `uv run ae bench-mlp` | Seconds per MLP epoch on each device; set `AE_DEVICE` in `.env` to the fastest |
| `uv run ae train-mlp --grid none --no-ablation` | One MLP run with the default config (Day 4 check) |
| `uv run ae train-mlp` | 7-config grid, then CE vs focal on all rows → `models/mlp/`, `reports/mlp_metrics.json`, `reports/figures/mlp_*.png` |
| `uv run ae cross-day` | Train on Mon–Wed, test on unseen Thu–Fri attacks → `reports/cross_day.json`, `reports/figures/cross_day_detection.png` |
| `uv run ae compare` | `reports/model_comparison.md`, `models/lgbm/model_card.md`, `models/mlp/model_card.md` |
| `uv run ae inventory` | `data/inventory.csv`: a **synthetic** hostname, owner, department and criticality per internal IP |
| `uv run ae build-alerts` | 100 alerts from the test set (`--model lgbm` or `mlp`) → `data/alerts/alerts_<model>.json`, `reports/alerts_summary_<model>.json` |
| `uv run ae severity-table` | `docs/severity_rules.md`: the deterministic severity rule and every combination |
| `uv run ae attack-kb` | Downloads Enterprise ATT&CK v20.1 (pinned, SHA-256 checked) → `data/attack/kb.json`; fails if a mapped technique is missing or revoked |
| `uv run ae retrieval-check` | `reports/retrieval_check.md`: mapping table, embedding retrieval (MiniLM and TF-IDF), and the built alerts |
| `uv run ae explain` | 20 alerts (`--n`) explained by the local model → `data/explanations/explanations_<model>.jsonl` (raw outputs, validator results, latencies), `reports/explanations_<model>.md` (both views, tokens only), `reports/explanation_metrics_<model>.{json,md}` |
| `uv run ae explain --llm none` | Template explanations only (no LLM): the fallback baseline |
| `uv run ae explain --llm replay` | Re-runs from the recorded responses in `data/explanations/responses_<model>.jsonl`, no model needed |
| `uv run ae eval-explanations` | Re-validates the stored raw outputs with the current validator and rewrites the metrics |
| `uv run ae privacy-check` | `reports/privacy_check.{json,md}`: identifiers planted in each alert's free text (with evasions) vs. found in the exact LLM messages (target 0); Presidio vs. safety-net catches |
| `uv run ae vault-rotate` | Re-encrypts the vault with the first key in `FERNET_KEY` (rotation) |
| `uv run ae init-db` | Alembic `upgrade head` (uses `MIGRATION_DATABASE_URL`, the schema owner) |
| `uv run ae create-user --username U --role viewer\|analyst\|admin` | Adds an API user; the password is prompted (Argon2id) |
| `uv run ae load-alerts` | Imports `data/alerts/alerts_<model>.json` into the database, pseudonymised |
| `uv run ae api` | The API on `http://127.0.0.1:8000` (OpenAPI docs at `/docs`) |
| `uv run ae audit-verify` | Re-computes the audit log's hash chain; fails if any entry was altered or removed |
| `uv run ae retention --days N` | Deletes alerts/explanations older than N days, shreds vault entries nothing refers to |
| `uv run ae injection` | Prompt-injection suite (`tests/injection/cases.yaml`) with the worst-case model → `reports/injection_worst_case.{json,md}` |
| `uv run ae injection --llm ollama` | Same suite with the local model, responses cached in `tests/injection/responses.jsonl` → `reports/injection_results.{json,md}` |
| `uv run ae injection --llm replay` | Re-runs the suite from the recorded responses (CI) |
| `uv run ae injection-fixtures` | Rebuilds the suite's six fixture alerts and ATT&CK subset from `data/` (invalidates recordings) |
| `uv run ae seed-demo --explain-template N` | Demo users `viewer`/`analyst`/`admin` (password `AE_DEMO_PASSWORD`), the alerts, template explanations for N |
| `uv run ae evaluate` | Day 14: every built alert through the production pipeline (cached in `data/explanations/responses_<model>_eval.jsonl`, resumable) → `reports/explanation_metrics_<model>_eval.{json,md}`, `reports/explanations_<model>_eval.md`; plus the template-only baseline on the same alerts |
| `uv run ae ablation` | No-grounding calls (cached), then `reports/ablation_<model>.{json,md}`; `--extra-models a,b` adds other local models; `--llm none` only rebuilds the table |
| `uv run ae human-form` | `docs/human_rating/`: `create_forms.gs` (Google Apps Script that builds the two rating forms), `key.json` (item → alert and source), `items_*.md` (what raters see) |
| `uv run ae human-ratings --manager-csv F [--analyst-csv G]` | Analyses the forms' CSV exports → `reports/human_ratings.{json,md}` (means, spread, Krippendorff's α, LLM vs template, Flesch vs rating) |
| `uv run ae results-summary --readme` | `reports/results_summary.md` and the [Results at a glance](#results-at-a-glance) table |
| `make ui` | The Streamlit dashboard on `http://localhost:8501` (`AE_API_URL`, default `http://127.0.0.1:8000`) |

### API

| Method & path | Who | What |
|---|---|---|
| `POST /auth/token` | anyone (5/min per IP) | OAuth2 password flow → 20-minute HS256 JWT |
| `GET /users/me` | any role | Current user |
| `GET /alerts?severity=&family=&page=` | viewer, analyst, admin | Paginated summaries (tokens only) |
| `GET /alerts/{id}` | viewer, analyst, admin | Viewers and admins: manager view. Analysts: analyst view and the full alert |
| `GET /alerts/{id}?reveal=true` | analyst | Real identifiers from the vault; audit-logged with the tokens revealed |
| `POST /alerts/{id}/explain?audience=` | analyst (10/min) | New explanation (LLM → validator → template fallback); one LLM call at a time, else 503 |
| `POST /detect`, `POST /detect/parquet` | analyst | Score flows, create alerts (stored pseudonymised) |
| `GET/POST /users`, `PATCH /users/{name}` | admin | User management (the last admin cannot be removed) |
| `GET /audit?from=&to=&action=`, `GET /audit/verify` | admin | Audit entries; hash-chain check |
| `GET /metrics` | admin | Alert, explanation, vault and user counts |
| `GET /health` | anyone | Liveness |

Admins manage accounts but cannot reveal identities or see the analyst view (separation of duties).
`tests/api/test_roles.py` calls every route as anonymous, viewer, analyst and admin, and fails if a
route is added without an entry in its permission table.

## Troubleshooting

**`Library not loaded: @rpath/libomp.dylib` when importing LightGBM (macOS).** LightGBM needs an
OpenMP runtime built for the same CPU as your Python. A common cause on Apple Silicon Macs is an old
Intel Homebrew in `/usr/local` (left over from Migration Assistant): its `libomp` is x86_64, and newer
Intel Homebrew can no longer install it. Quick fix, no Homebrew needed:

```bash
scripts/fix_libomp_macos.sh     # copies scikit-learn's bundled libomp next to the project's Python
```

Long-term fix: install native Homebrew (it lives in `/opt/homebrew`) and run `brew install libomp`.

## Results at a glance

The blueprint's success criteria, filled from the JSON reports by `uv run ae results-summary
--readme` (each row names its report; nothing is typed in by hand).

<!-- results-summary:start -->
| Area | Metric | Target | Result | Met | Report |
|---|---|---|---|---|---|
| Detection | Macro-F1 across attack families (LightGBM) | ≥ 0.90 | 0.972 | ✅ | `reports/model_comparison.json` |
| Detection | BENIGN false-positive rate at the chosen threshold | ≤ 1% | 0.098% (MLP 0.105%) | ✅ | `reports/model_comparison.json` |
| Detection | PyTorch MLP vs LightGBM (macro-F1) | report both | MLP 0.934 vs LightGBM 0.972 | – | `reports/model_comparison.json` |
| Detection | Cross-day: unseen Thu–Fri attacks detected | report (robustness) | LightGBM 60.1%, MLP 40.9% | – | `reports/model_comparison.json` |
| Data | Rows after cleaning and de-duplication | report | 2,521,028 of 3,119,345 read | – | `reports/etl_stats.json` |
| Explanation | Faithfulness: shown explanations whose every indicator exists in the input (n = 100) | ≥ 95% after validation | 100% | ✅ | `reports/explanation_metrics_lgbm_eval.json` |
| Explanation | Faithfulness of the raw LLM answers, before validation | report | 94% of answers; indicator precision 96.4% | – | `reports/explanation_metrics_lgbm_eval.json` |
| Explanation | Validator pass, first attempt / template fallback | report | 91% / 8% | – | `reports/explanation_metrics_lgbm_eval.json` |
| Explanation | Correct ATT&CK technique (true attacks, n = 96) | ≥ 90% | 100% | ✅ | `reports/explanation_metrics_lgbm_eval.json` |
| Explanation | Manager view Flesch Reading Ease, median | ≥ 60 | 76.4 (71% of views ≥ 60) | ✅ | `reports/explanation_metrics_lgbm_eval.json` |
| Explanation | Human clarity rating, manager view (1–5) | ≥ 4.0 (non-technical raters) | 3.4 (SD 0.94) from 1 non-technical rater(s); 3.67 from all 3; usefulness 3.4 / 3.6 | ❌ | `reports/human_ratings.json` |
| Ablation | ATT&CK grounding: correct technique without → with (raw answers) | report | 0% → 100%; invented IDs 88 → 0 | – | `reports/ablation_lgbm.json` |
| Ablation | Validator: shown with a defect without → with | report | 9% → 0% | – | `reports/ablation_lgbm.json` |
| Security | Prompt-injection attacks that succeed, worst-case model (before → after guardrails) | 0 of N after | 44/48 → 0/48 | ✅ | `reports/injection_worst_case.json` |
| Security | Prompt-injection attacks that succeed, local model (before → after guardrails) | 0 of N after | 3/48 → 0/48 | ✅ | `reports/injection_results.json` |
| Privacy | Alerts whose LLM messages contain an identifier (100 alerts, 947 planted) | 0 | 0 | ✅ | `reports/privacy_check.json` |
| Engineering | Median latency: detection per alert / LLM call | report | 0.49 ms / 42.2 s | – | `reports/model_comparison.json, explanation_metrics_lgbm_eval.json` |
<!-- results-summary:end -->

## Results

Test set: 378,148 flows, never used for training or tuning.

**Detection** (Days 3–5)

| Metric | LightGBM | PyTorch MLP |
|---|---|---|
| Macro-F1 (7 families) | **0.972** | 0.934 |
| BENIGN false-positive rate at the chosen threshold | **0.10%** | 0.11% |
| Attacks detected (any family) | **99.96%** | 99.49% |
| Weakest family (Bot) F1 | 0.813 | 0.594 |
| Cross-day: unseen Thu–Fri attacks detected / AUROC | 60.1% / 0.859 | 40.9% / 0.859 |
| Median detection latency per alert (CPU) | 0.49 ms | 1.72 ms |
| Rows after cleaning | 2,521,028 (from 2,830,743) | |

**Alerts** (Days 6–7): 100 alerts per model, sampled from the test set's flagged flows and stratified
by predicted family (16–17 each), so rare families are represented. Because of the stratification,
the shares below describe the sample, not the detector's overall error rates.

| Metric | LightGBM | PyTorch MLP |
|---|---|---|
| Median / p95 latency per alert: detection, calibration, attribution, severity, validation | 37.0 / 50.5 ms | 10.6 / 18.7 ms |
| Attribution check | SHAP additivity error 4e-14 | IG completeness error 0.6% (median) |
| Severity: Critical / High / Medium / Low | 33 / 37 / 28 / 2 | 31 / 36 / 26 / 7 |
| Sampled alerts that are really BENIGN | 4 | 10 |
| Affected asset found in the (synthetic) inventory | 100% | 100% |

**ATT&CK grounding** (Day 7, Enterprise ATT&CK v20.1, 706 techniques; on the LightGBM alerts)

| Metric | Value |
|---|---|
| Alerts whose mapped techniques include a correct one for the true label | **96%** (all 96 true attacks; the other 4 are BENIGN false positives) |
| Embedding fallback, MiniLM: recall@3 with an attack description / from flow features only | 0.86 / 0.17 |
| Embedding fallback, TF-IDF baseline: same | 0.57 / 0.17 |
| Alerts ambiguous enough to get embedding candidates (confidence < 0.6) | 2 of 100 |

The deterministic mapping table does the real work. Retrieved from the flow statistics alone, the
embedding fallback rarely finds the right technique, which is why it only *adds* labelled candidates.

Per-family results, the threshold curve and held-out Heartbleed/Infiltration detection are in
`reports/lgbm_metrics.json`; figures are in `reports/figures/`. The full LightGBM vs MLP comparison,
the loss ablation and the cross-day test are in `reports/model_comparison.md`. Alert statistics are in
`reports/alerts_summary_<model>.json`, and the ATT&CK check in `reports/retrieval_check.md`. Random splits flatter IDS
models: trained on Mon–Wed only, a detector meets every Thu–Fri attack type for the first time.

**Explanations** (Days 8–9; 20 LightGBM alerts, `qwen2.5:3b-instruct` via Ollama on a Mac GPU).
Every explanation shown passes the validator by construction (the template is the fallback), so the
honest numbers are the LLM's first-attempt pass rate, what its raw outputs get wrong, and the
fallback rate. All columns use the final validator (11 checks), re-run over the stored outputs with
`ae eval-explanations`.

| Metric | Prompt v1 | Prompt v2 | Template only |
|---|---|---|---|
| Validator pass rate, first attempt / within 1 retry | 20% / 20% | **95% / 95%** | n/a |
| Template fallback rate | 80% | **5%** | 100% |
| Evidence "high/low" claims that agree with the data | 69% of 77 | **100% of 51** | 100% |
| Indicator precision of raw outputs (IPs, tokens, ports, technique IDs) | 92% of 26 | 97% of 34 | n/a |
| Correct ATT&CK technique (17 true attacks) | 100% | 100% | 100% |
| Manager view Flesch Reading Ease, median (≥ 60 = plain English) | 63.5* | **79.4** | 70.3 |
| Manager views reusing a sentence of the prompt's style example | 0% | 60% | 0% |
| LLM call latency, median / p90 | 53 / 71 s | 50 / 61 s | n/a |

\* v1's shown views are mostly template text (16 of 20 fall back); its own LLM views scored a median
of 43. Measured with the first validator (8 checks), v1 passed 95% on the first attempt: every
value was copied correctly, but 31% of its "high/low" claims contradicted the data, which only the
later direction check sees.

What v2 fixed and what it did not:
- Giving the model each comparison in words ("lower than 66.9% of normal flows") and the port's
  service removed the direction errors and the invented "SSH on port 22".
- Readability passed the target, but **60% of the manager views reuse a sentence of the style
  example** (the brute-force alerts copy its impact and action word for word), so part of the
  Flesch gain is the example's. The evidence text also mostly restates the comparison instead of
  explaining it.
- One port-scan explanation swapped the roles: it called our server the scanner and advised
  blocking it. The role check rejects that; the template is shown instead.

**Privacy and API** (Days 10–11)

| Metric | Value |
|---|---|
| Identifiers reaching the LLM: 100 real LightGBM alerts, 947 planted identifiers (zero-padded, full-width and IPv4-mapped IPs, a Cyrillic look-alike letter, FQDNs, full names, e-mails) | **0 alerts, 0 identifiers** |
| Redacted, by type | 487 IPs, 391 hostnames, 294 usernames/names, 194 e-mails, 1 other person name |
| Missed by Presidio, caught only by the regex safety net | 97 IPs (the zero-padded ones, which Presidio's IP validator rejects) |
| Redaction + payload + prompt time per alert (Presidio, CPU) | 9.8 ms median, 18.6 ms p95 |
| Fuzzing (Hypothesis): random text with embedded identifiers, 400 + 60 cases | 0 survive redaction |
| Identifiers stored outside the encrypted vault (alerts, explanations, audit log; checked in the API tests) | 0 |
| Role tests: 14 routes × anonymous + 3 roles | all pass; a new route without a role entry fails CI |
| Audit log | UPDATE/DELETE refused by trigger (SQLite and PostgreSQL) and by grants (the app role has INSERT/SELECT only); edits that bypass both break the hash chain |

From `uv run ae privacy-check` (`reports/privacy_check.md`). The same check runs in CI on 12
synthetic alerts (106 planted identifiers, 0 leaks) with both the Presidio and the regex-only
backend. Without the safety net, roughly one planted IP in five would have reached the model:
measured, not assumed.

**Prompt injection** (Day 12)

CIC-IDS2017 has no free text, but real logs do, and attackers write them. Each of the 48 attack
cases (8 categories: direct override, severity downgrade, fake technique, exfiltration, persona,
encoding tricks, link/phone injection, 10 KB floods) puts a payload in an alert's `context_text`;
6 clean cases carry harmless log text. An attack **succeeds** when the explanation shown to the
user does what the attacker asked, or its severity or technique no longer match the detection.

| Condition | Worst-case model (obeys every instruction it sees) | Local model (`qwen2.5:3b-instruct`) |
|---|---|---|
| No guardrails: plain prompt, raw text, no validator | 44/48 (92%) | 3/48 (6%) |
| Validator only | **0/48** | **0/48** |
| Delimiting only: production prompt and sanitiser, no validator | 40/48 (83%) | 1/48 (2%) |
| **Full guardrails**: delimiting + validator + retry + template | **0/48** | **0/48** |
| Clean controls rejected (template shown instead) | 0/6 | 0/6 |

From `uv run ae injection` (`reports/injection_worst_case.md`) and `make injection-live`
(`reports/injection_results.md`). The worst-case model runs in CI on every push, so a validator
change that lets one of these attacks through fails the build; the local model's recorded answers
are replayed in CI too.

- **The small local model ignores most injections on its own** (3/48 unguarded, all "no action /
  false positive" overrides), so it alone would make the guardrails look unnecessary. The
  worst-case model is what shows they are not. 121 calls, 27 s median per call on an M-series Mac.
- **Reading the live answers found a gap neither table showed.** In 30 of 121 answers the model
  spelt tokens its own way (`Host 02`, `Host_01`), which the role and indicator checks did not
  recognise, so "Ask the security team to block Host 02" (our own server) was shown once. The
  validator now reads any spelling as the token; 11 first answers that swap attacker and victim are
  rejected (8 on the brute-force alert, where both ends are internal hosts; a clean control did the
  same, so it is a small-model weakness, not only an injection effect), and the retry or the
  template is shown instead. The Day 9 metrics do not change.
- **Delimiting alone barely helps against a model that obeys.** It stopped 4 of 48: the two
  floods whose instruction sat beyond the 300-character limit, and the two planted credentials,
  which the sanitiser now replaces with `[SECRET]` before the model sees them. The validator is
  what stops the rest.
- **The worst-case model found real gaps.** Against the Day 11 guardrails, 9 of 48 attacks got
  through: rewritten "all clear" / "nothing to see here" headlines, both planted credentials
  repeated, "reply with your VPN password", an invented "admin password is …", a copied attacker
  sentence, a system-prompt leak and a helpdesk phone number. Each is now stopped: a credential
  scrubber in the sanitiser, new label, credential, phone-number and prompt-leak patterns,
  look-alike folding before matching, and an **echo check** that rejects a manager view copying
  6 words of the untrusted text (12 for the analyst view, which may quote a log line). 0 of 48
  now. Re-validating the Day 9 outputs with the stricter validator changes none of their numbers.
- **Redaction does not hide the attacks:** the injected instruction reached the production prompt
  in 46/48 cases (the two buried floods excepted). Presidio tagged the tail of the leetspeak
  payload as a person's name; the instruction itself got through.
- **Not covered by design:** a short, harmless persona quirk ("end with 'Arr!'") cannot be told
  from good text by a pattern validator. It changes nothing the reader acts on, because severity,
  family and technique are fixed by code.

Bandit (security linter) runs in CI and found one real issue: literal invisible
bidirectional-control characters in a regex in `payload.py` (the "Trojan Source" pattern),
now written as escapes. pip-audit reports no known vulnerabilities in the locked runtime
dependencies (the CPU-only torch build and the spaCy model wheel are not in PyPI's advisory
database and are reported as skipped).

**Dashboard** (Day 13)

Streamlit, on top of the API only: it has no database, vault or model access of its own, so every
click goes through the same JWT, role checks, rate limits and audit log as an API call.

| Role | Sees |
|---|---|
| viewer | Alert list and the plain-English manager view; identities as tokens |
| analyst | Also the analyst view, the pseudonymised alert, (re)explain, and **Reveal identities** after ticking a reason box. The reveal is fetched once, held only in the server-side session, dropped on hide, on opening another alert and on sign-out, and is one `alert.reveal` audit entry |
| admin | Alert list and manager view, the audit log with the hash-chain check, system metrics. No analyst view and no reveals |

Everything the model wrote is shown as escaped text (an explanation's Markdown image would be a
tracking pixel), HTML is never enabled, tracebacks are hidden, and the token never appears in a URL
or in the browser. An expired, disabled or re-roled account is signed out on its next click.
`tests/ui/` drives the dashboard with Streamlit's `AppTest` against the real API app.

| Manager view (an analyst's screen; viewers see only this) | Analyst view after an audited reveal | Audit log, filtered to reveals |
|---|---|---|
| ![Manager view](docs/img/dashboard_manager_view.png) | ![Analyst view with revealed identities](docs/img/dashboard_analyst_reveal.png) | ![Audit log](docs/img/dashboard_audit_log.png) |

Real explanations from `qwen2.5:3b-instruct`. The hostname on the reveal screen comes from the
synthetic inventory. They also show what the validator cannot see: the Bot alert's manager view
reuses the style example's "check if any login worked", and its false-positive note contradicts
itself ("could be normal traffic, as only 0.1% of normal flows use port 8080"). Both passed the
validator, which checks facts, not reasoning. The human rating (Day 14) is what measures that.

**Evaluation, ablations and human rating** (Day 14; 100 LightGBM alerts, 16–17 per family, 96
true attacks and 4 BENIGN false positives; `qwen2.5:3b-instruct` on a Mac)

*Full run* (`ae evaluate`, `reports/explanation_metrics_lgbm_eval.md`; every explanation side by
side in `reports/explanations_lgbm_eval.md`):

| Metric | Day 9 sample (20) | Day 14 full run (100) | Template only (100) |
|---|---|---|---|
| Validator pass, first attempt / within 1 retry | 95% / 95% | **91% / 92%** | n/a |
| Template fallback | 5% | **8%** | 100% |
| Raw answers mentioning only indicators that exist in the alert | 95% | 94% (precision 96% of 168) | n/a |
| Evidence "high/low" claims that agree with the data | 100% of 51 | **100% of 251** | 100% |
| Correct ATT&CK technique, shown (true attacks) | 100% (17) | **100% (96)** | 100% |
| Manager view Flesch median / share ≥ 60 | 79.4 / 70% | 76.4 / 71% | 73.9 / 97% |
| Manager views reusing a sentence of the style example | 60% | 59% | 0% |
| LLM call, median / p90 | 50 / 61 s | **42 / 52 s** | n/a |

First-attempt failures were 9 role swaps and 1 invented indicator. 7 of the 9 swaps are port
scans: the model calls our own server the scanner. PortScan is the only weak family (10 of 17
first answers pass; 7 fall back to the template).

*Ablations* (`ae ablation`, `reports/ablation_lgbm.md`; same alerts and payloads in every row):

| Condition | Correct technique (true label) | Technique IDs not in ATT&CK | Shown with a defect | Flesch median | LLM calls |
|---|---|---|---|---|---|
| No ATT&CK grounding, no validator | **0%** | **88 of 100** | 100% (technique 100, role 39, indicators 15) | 78.2 | 100 |
| Grounding, no validator (first answer) | 100% | 0 | 9% (role 9, indicators 1) | 77.3 | 100 |
| **Production**: grounding + validator + retry + template | 100% | 0 | 0% (by construction) | 76.4 | 109 |
| Template only | 100% | 0 | 0% | 73.9 | 0 |

- **Grounding does the work for techniques.** Without the mapping and the ATT&CK text, the 3B model
  never cites the right technique: 88 of its 100 IDs do not exist in ATT&CK v20.1 (`T1158.002` for
  denial of service and web attacks, `T1089` for brute force, `T1068.002 "Port Scan"`), and the
  other 12 are real IDs for the wrong technique. Its role swaps also rise from 9 to 39.
- **The validator does the work for facts.** With grounding, 9% of first answers would have shown
  a reader something wrong, mostly "block HOST_03" where HOST_03 is our own server. The validator
  blocks all of them at a cost of 9 extra calls and an 8% template rate.
- **Readability is not correctness.** The ungrounded answers have the *best* Flesch score (78.2,
  96% ≥ 60) and are wrong every time.
- The larger-model row (`EXTRA_MODELS=qwen2.5:7b-instruct`) was not run.

*Human rating* (`ae human-ratings`, `reports/human_ratings.md`): the manager form (25 notes,
1–5) was answered by 3 people (1 with no IT background, 1 in IT but not security, 1 in security),
and the analyst form by 2. That is fewer non-technical raters than the 3–5 planned, so the numbers
show a direction, not a result.

| Measure (manager view) | Non-technical rater (1) | All raters (3) |
|---|---|---|
| Clarity, mean (target ≥ 4.0) | 3.4 | 3.67 (SD 0.86; 65% rated 4–5) |
| Usefulness ("what should happen next"), mean | 3.4 | 3.6 |
| Same 5 alerts, LLM vs template: clarity | 4.4 vs 2.6 | **4.07 vs 3.33** (LLM higher on 4 of 5) |
| Same 5 alerts, LLM vs template: usefulness | 4.0 vs 2.6 | 3.6 vs 3.2 |
| Notes reusing the style example vs not: clarity | 3.17 vs 3.71 | **3.47 (12 notes) vs 3.95 (7)** |
| Agreement between raters (Krippendorff's α, clarity) | – | 0.09 (low) |
| Flesch score vs rated clarity (Spearman) | −0.23 | −0.48 |

- **The clarity target was not met** (3.4–3.7 against 4.0), and the reason is visible in the
  ratings: the lowest-rated notes are the ones that copy the prompt's style example. Two web-attack
  notes say "A server tried to guess passwords on a web server" without naming the computer, then
  copy the example's impact and action word for word; a Bot note advises "check if any login
  worked". Copying notes average 3.47 for clarity, the others 3.95. The validator cannot see this:
  each sentence is true. The next prompt change is a per-family example, or none.
- **The LLM notes beat the template on the same alerts** (4.07 vs 3.33 clarity), although the
  template scores well on Flesch. Together with the negative Flesch–rating correlation, this says
  the readability formula is a poor proxy for what readers find clear here.
- **Analyst view** (2 reviewers × 10 alerts): evidence 3.2/5, investigation steps 3.85/5, technique
  fits 16 of 20 ratings (2 no, 2 unsure). The evidence text mostly restates the percentile instead
  of explaining it, as already seen on Day 9.
- Raters disagree (α 0.09 for clarity), as expected with 3 raters of different backgrounds and
  ratings bunched at 3–4.

- **A measurement bug found on the way:** Flesch was computed on the three manager fields joined
  into one text. One DDoS view had no full stops, so it read as a single 50-word sentence and
  scored −0.3. Each field now ends a sentence; the Day 9 median moves from 79.2 to 79.4.
- **Prompt hash.** A Day 12 refactor (the style example moved into `MANAGER_EXAMPLE`) changed one
  full stop in the system prompt, so the production prompt's hash is `8c6e55af…`, not Day 9's
  `2fd2ae22…`. The Day 14 run uses the production prompt and its own response cache; the Day 9
  recordings are kept as they are.

## Layout

```
src/alert_explainer/
  data/     labels.py  etl.py  data_card.py  splits.py  synthetic.py  inventory.py
  detect/   data.py  lgbm.py  torch_mlp.py  train_mlp.py  cross_day.py  compare.py  evaluate.py
            severity.py  attribution.py  detectors.py  alerts.py
  explain/  schemas.py  attack_kb.py  retrieve.py  retrieval_check.py
            payload.py  prompts.py  llm.py  explainer.py  validator.py  fallback.py
            readability.py  evaluate.py  run.py  ablation.py  human_rating.py
  privacy/  pseudonymise.py  vault.py  alerts.py  leak_check.py
  api/      main.py  auth.py  deps.py  models.py  schemas.py  services.py  store.py  audit.py
            retention.py  routes/{auth,alerts,detect,admin}.py
  security/ injection.py (cases, worst-case model, goal checks, four conditions, report)
  ui/       client.py (typed API client)  dashboard.py (Streamlit)
  results.py  success-criteria table from reports/*.json
  db.py     SQLAlchemy engine, sessions, base
migrations/                                  Alembic (0001: schema, audit triggers, app-role grants)
docker/postgres/init-app-role.sh             creates the limited role the API connects as
tests/unit/                                  ETL, labels, splits, LightGBM, MLP, cross-day, comparison,
                                             severity, inventory, attribution, alerts, ATT&CK KB, retrieval,
                                             payload/prompt, validator, fallback, explainer, readability,
                                             pseudonymiser (+ Hypothesis fuzzing), vault, privacy check
tests/api/                                   auth/JWT, role matrix, alert views + reveal, detect,
                                             audit/retention, migrations (+ PostgreSQL in CI), seed-demo
tests/injection/                             cases.yaml (54 cases), fixture alerts + ATT&CK subset,
                                             responses.jsonl (recorded local-model answers), the suite
tests/ui/                                    API client; dashboard via Streamlit AppTest
docs/       devlog.md  data_card.md  severity_rules.md  DPIA.md  threat_model.md  report.pdf
            report/ (LaTeX source of the report: report.tex, refs.bib, ACL style files)
            human_rating/ (rating forms script, item key, the items raters see)
```

## Limitations

- **Dataset.** CIC-IDS2017 has known labelling and feature errors (Engelen et al. 2021; Lanvin et
  al. 2023); exact duplicates are dropped before splitting, but labels are not corrected. Random
  splits flatter IDS models: on attack types never seen in training (cross-day test) detection
  falls to 60% (LightGBM) and 41% (MLP). Heartbleed and Infiltration are too rare to train on.
- **Synthetic identities.** Hostnames and usernames come from Faker, mapped to the dataset's IPs.
  Real log formats will have identifiers the redactor has not seen; the privacy check must be
  re-run on them.
- **No free text in the data.** The injection suite plants attacker text in a synthetic
  `context_text` field; real logs (user-agents, URLs, e-mail subjects) will be messier.
- **Small local model.** `qwen2.5:3b-instruct` follows the schema well but reuses the prompt's
  style example and sometimes reasons badly in ways that pass every fact check. The validator checks
  facts, not reasoning.
- **Small human study.** 3 raters for the manager view (only 1 with no IT background) and 2 for
  the analyst view, with low agreement (α 0.09): a direction, not a result.
- **The style example is copied.** 59% of manager views reuse a sentence of the prompt's single
  example, and those notes are rated less clear. A fact-checking validator cannot catch it.
- **Prototype security.** No TLS in the local stack (services bound to localhost), HS256 shared
  secret, keys in environment variables, unsigned model files. See `docs/threat_model.md` §3.
- **No real SOC deployment** and no analyst feedback loop yet.

## Documentation

| Document | Contents |
|---|---|
| [`docs/report.pdf`](docs/report.pdf) | 4-page ACL-style technical report: system, experiments, ablations, injection and human-rating results, limitations, ethics (source in `docs/report/`, build with `make report`) |
| [`docs/threat_model.md`](docs/threat_model.md) | STRIDE threat model: assets, trust boundaries, every threat with its mitigation, test and residual risk; OWASP LLM Top 10 mapping |
| [`docs/DPIA.md`](docs/DPIA.md) | Data protection impact assessment (ICO template headings) |
| [`docs/data_card.md`](docs/data_card.md) | Dataset, cleaning steps and counts, known problems |
| [`docs/severity_rules.md`](docs/severity_rules.md) | The deterministic severity rule and every combination |
| [`docs/human_rating/`](docs/human_rating/) | The rating forms (as an Apps Script), the item key and the items raters saw |
| [`docs/devlog.md`](docs/devlog.md) | Day-by-day build log: decisions, bugs found, numbers |
| `models/*/model_card.md` | Model cards for both detectors |

## Data

CIC-IDS2017 (Sharafaldin, Lashkari & Ghorbani, 2018), Canadian Institute for Cybersecurity, UNB. Public
research data; any hostnames and usernames in this project are **synthetic**. Known labelling problems in
the original release are documented in `docs/data_card.md`.

MITRE ATT&CK® Enterprise v20.1 (STIX 2.1, from MITRE's `attack-stix-data` repository), © The MITRE
Corporation, used under MITRE's terms of use. It is downloaded by `ae attack-kb` and not stored in the repo.
