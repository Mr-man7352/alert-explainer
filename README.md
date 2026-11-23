# Alert Explainer

**LLM explanations for network intrusion detection, built secure by design.**

An ML detector flags attacks in network-flow data (CIC-IDS2017). Each alert is then explained in plain
English at two levels: a short **manager view** (what happened, how serious, what to do) and a detailed
**analyst view** (evidence, MITRE ATT&CK technique, investigation steps). Identities are pseudonymised
before the LLM sees them, the API is authenticated and role-based, every action is audit-logged, and a
prompt-injection suite runs in CI.

> **Status (22 Nov 2026):** Days 1–13 code done: repo, data pipeline, LightGBM baseline, PyTorch MLP
> with tuning and a focal-loss ablation, cross-day robustness test, model comparison and model cards;
> synthetic asset inventory, deterministic severity, per-alert SHAP / Integrated Gradients
> attributions and the `Alert` builder; a pinned MITRE ATT&CK knowledge base with a verified
> family → technique mapping and an embedding fallback; a local-LLM explainer (Ollama, JSON-schema
> output, manager and analyst views) behind an output validator with a deterministic template
> fallback, and faithfulness/readability metrics; **Presidio pseudonymisation of free text with a
> Fernet-encrypted vault (Day 10); a FastAPI service with OAuth2/JWT, Argon2, three roles, rate
> limits and a hash-chained, append-only audit log on PostgreSQL (Day 11); a 54-case
> prompt-injection suite measured with and without the guardrails, plus Bandit, pip-audit and
> Gitleaks in CI (Day 12); a Streamlit dashboard with role-based views, audited reveals and the
> audit log (Day 13)**. Evaluation, DPIA, threat model and report follow (see `docs/devlog.md`).

## Design principles

1. **The ML model detects; the LLM only explains.** Family, confidence and severity come from
   deterministic code; the LLM cannot change them.
2. **The LLM is an untrusted component.** Its input contains attacker-controlled text, so its output is
   validated before anyone sees it, and it has no tools or write access.
3. **Data minimisation first.** The LLM receives only the fields it needs, with identities pseudonymised.
4. **Local by default.** An open-weights model via Ollama, so security logs never leave the machine.
5. **Every claim is measured.** Detection, faithfulness, readability and injection robustness all have numbers.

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
fallback rate. All columns use the final validator (10 checks), re-run over the stored outputs with
`ae eval-explanations`.

| Metric | Prompt v1 | Prompt v2 | Template only |
|---|---|---|---|
| Validator pass rate, first attempt / within 1 retry | 20% / 20% | **95% / 95%** | n/a |
| Template fallback rate | 80% | **5%** | 100% |
| Evidence "high/low" claims that agree with the data | 69% of 77 | **100% of 51** | 100% |
| Indicator precision of raw outputs (IPs, tokens, ports, technique IDs) | 92% of 26 | 97% of 34 | n/a |
| Correct ATT&CK technique (17 true attacks) | 100% | 100% | 100% |
| Manager view Flesch Reading Ease, median (≥ 60 = plain English) | 63.5* | **79.2** | 70.3 |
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
synthetic inventory. They also show what Day 14 has to measure: the Bot alert's manager view
reuses the style example's "check if any login worked", and its false-positive note contradicts
itself ("could be normal traffic, as only 0.1% of normal flows use port 8080"). Both passed the
validator, which checks facts, not reasoning.

## Layout

```
src/alert_explainer/
  data/     labels.py  etl.py  data_card.py  splits.py  synthetic.py  inventory.py
  detect/   data.py  lgbm.py  torch_mlp.py  train_mlp.py  cross_day.py  compare.py  evaluate.py
            severity.py  attribution.py  detectors.py  alerts.py
  explain/  schemas.py  attack_kb.py  retrieve.py  retrieval_check.py
            payload.py  prompts.py  llm.py  explainer.py  validator.py  fallback.py
            readability.py  evaluate.py  run.py
  privacy/  pseudonymise.py  vault.py  alerts.py  leak_check.py
  api/      main.py  auth.py  deps.py  models.py  schemas.py  services.py  store.py  audit.py
            retention.py  routes/{auth,alerts,detect,admin}.py
  security/ injection.py (cases, worst-case model, goal checks, four conditions, report)
  ui/       client.py (typed API client)  dashboard.py (Streamlit)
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
docs/       devlog.md  data_card.md  severity_rules.md
```

## Data

CIC-IDS2017 (Sharafaldin, Lashkari & Ghorbani, 2018), Canadian Institute for Cybersecurity, UNB. Public
research data; any hostnames and usernames in this project are **synthetic**. Known labelling problems in
the original release are documented in `docs/data_card.md`.

MITRE ATT&CK® Enterprise v20.1 (STIX 2.1, from MITRE's `attack-stix-data` repository), © The MITRE
Corporation, used under MITRE's terms of use. It is downloaded by `ae attack-kb` and not stored in the repo.
