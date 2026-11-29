# Data Protection Impact Assessment (DPIA)

**Project:** Alert Explainer · **Date:** 26 Nov 2026 · **Author:** Manish Sahu · **Review:** before any
use on real logs, and whenever the data, model or hosting changes

Structured on the ICO's DPIA template. This is a student research prototype: the data are a public
research dataset and all hostnames and usernames are **synthetic**. The assessment is written as if
the system were deployed by a security team on its own network logs, which is the case the design
is for. It is not legal advice.

## 1. Need for a DPIA

The system uses a new technology (a large language model) to process network monitoring data, which
is systematic monitoring of staff devices and contains personal data (IP addresses tied to devices
and users; hostnames and usernames). Both are on the ICO's list of processing likely to result in a
high risk, so a DPIA is required before deployment.

## 2. Description of the processing

| | |
|---|---|
| **Nature** | Network flow records are scored by an ML detector (LightGBM). Flagged flows become alerts with a deterministic severity. An LLM running **locally** (Ollama, `qwen2.5:3b-instruct`) writes a plain-English manager view and a technical analyst view of each alert. Users read alerts through an authenticated API and dashboard |
| **Personal data** | IP addresses; hostnames, device owners' usernames and departments from an asset inventory; e-mail addresses or names that may appear in free-text log fields. **In this project:** CIC-IDS2017 IPs (a lab network, no real people) and a Faker-generated inventory. No special-category or criminal-offence data is intended; free text could contain anything, which is why it is redacted |
| **Data subjects** | Staff whose devices appear in traffic; external parties whose addresses appear as sources |
| **Scope** | 2.5 M flows after cleaning; 100 alerts per evaluation run; retention of alerts, explanations and vault entries 30 days by default (`AE_RETENTION_DAYS`) |
| **Recipients** | Viewers (managers): manager view, pseudonymised. Analysts: analyst view, may reveal identities. Admins: user management and audit log, no identities. **No third party**: the LLM runs on the same machine; no data leaves it |
| **Purpose** | Detect and explain network attacks so that security staff and non-technical managers can respond faster and more consistently (alert triage) |

## 3. Consultation

For a deployment: the information security team (owners of the logs), the DPO, IT staff
representatives (whose devices are monitored), and the analysts who use the output. In this
project: the human-rating study with non-technical readers (`reports/human_ratings.md`) stands in
for user consultation on the explanations.

## 4. Necessity and proportionality

- **Lawful basis:** legitimate interests (UK GDPR Art. 6(1)(f)); ensuring network and information
  security is recognised as a legitimate interest (Recital 49). A legitimate interests assessment
  would accompany a deployment.
- **Necessity:** the security team already processes these logs; the system adds explanations, not
  new collection. Identities are needed only to act on an alert, so they are hidden by default and
  revealed to an analyst on request.
- **Minimisation:** the LLM receives only the fields it needs (`schemas.LLM_FIELDS`), never raw flow
  rows, with every identifier replaced by a stable token (`HOST_03`); free text is redacted and
  capped at 300 characters. Alerts, explanations and the audit log store tokens only.
- **Accuracy:** detection, confidence and severity come from deterministic code and are never
  changed by the LLM; every explanation is validated against the alert before anyone sees it, with a
  deterministic template as the fallback.
- **No solely automated decisions with legal or similarly significant effects** (Art. 22): alerts
  inform a human analyst, who decides what to do.
- **Rights:** access and erasure requests can be met by token lookup in the vault; retention
  shreds vault entries so old tokens can no longer be resolved.
- **International transfers:** none (local model, local database).

## 5. Risks

| # | Risk to individuals | Likelihood | Severity | Overall |
|---|---|---|---|---|
| R1 | Identities disclosed to an LLM provider or logged by it | Possible (if a hosted API were used) | Significant | High |
| R2 | Vault or database breach exposes who did what on the network | Remote | Significant | Medium |
| R3 | Wrong or invented claim about a person's device ("HOST_03 attacked us") leads to unfair suspicion | Possible | Significant | High |
| R4 | Prompt injection makes the explanation downgrade a real attack or tell staff to do something harmful | Possible | Significant | High |
| R5 | Over-retention of monitoring data | Probable without a schedule | Minimal | Medium |
| R6 | Function creep: staff monitoring beyond security purposes | Possible | Significant | Medium |
| R7 | Unauthorised re-identification by an insider | Possible | Significant | Medium |

## 6. Measures to reduce the risks

| Risk | Measures | Evidence | Residual |
|---|---|---|---|
| R1 | Local model only; pseudonymisation (Presidio + inventory deny-lists + regex net) before the prompt | `reports/privacy_check.md`: 947 planted identifiers, 0 reached the model; CI test | Low |
| R2 | Fernet-encrypted vault, key outside the repo and rotatable; tokens only elsewhere; database bound to localhost; app role without UPDATE/DELETE on the audit log | `tests/unit/test_vault.py`, API tests | Low–medium (key in an environment variable) |
| R3 | Severity and family deterministic; validator rejects any indicator not in the alert and attacker/victim role swaps; false-positive considerations required in the analyst view; human decides | `reports/explanation_metrics_lgbm_eval.md`, `reports/ablation_lgbm.md` | Medium: reasoning errors that pass fact checks remain (threat model §4) |
| R4 | Delimited untrusted data, sanitiser, output validator, template fallback, 54-case injection suite in CI | `reports/injection_*.md`: 0/48 attacks succeed under the guardrails | Low |
| R5 | `ae retention` (default 30 days); vault shredding; audit log keeps no identifiers | `tests/api/test_audit.py` | Low once scheduled |
| R6 | Purpose limited to security alerts; roles; every reveal audited with user and time | `tests/api/test_roles.py`, audit log | Low–medium (policy) |
| R7 | Reveal limited to analysts, requires a reason in the dashboard, one audit entry per reveal; admins cannot reveal; hash-chained audit log | `tests/api/test_audit.py`, `tests/ui/test_dashboard.py` | Low |

## 7. Sign-off and outcome

| Item | Decision |
|---|---|
| Measures approved by | Project owner (Manish Sahu), 26 Nov 2026, for research use on public and synthetic data |
| Residual risk | Acceptable for research use. **Before use on real logs:** DPO review, a legitimate interests assessment, scheduled retention, TLS and a secrets manager, and a re-run of the privacy and injection checks on the organisation's own log formats |
| Consultation outcome | Human-rating results recorded in `reports/human_ratings.md` |
| DPO advice | Not obtained (student project) |
| Review date | On any change to data sources, model, hosting or retention |
