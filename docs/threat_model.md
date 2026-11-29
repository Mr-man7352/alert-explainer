# Threat model (STRIDE)

**System:** Alert Explainer · **Version:** Day 15, 26 Nov 2026 · **Author:** Manish Sahu
**Scope:** the code in this repository run as documented (`docker compose up` on one machine, Ollama
on the host). A real deployment would add TLS, a reverse proxy, central logging and key management;
those are listed as residual risks, not claimed as done.

Every mitigation below names the code that implements it and, where there is one, the test or report
that shows it works. "Residual" is what is still open.

## 1. What we protect

| Asset | Why it matters |
|---|---|
| Real identities (IPs, hostnames, usernames, e-mails) in alerts | Personal data (UK GDPR); also tells an attacker which machines and people to target |
| Pseudonym vault and `FERNET_KEY` | Together they undo the pseudonymisation |
| Detection result: family, confidence, severity | Analysts and managers act on it; a downgraded "Critical" is a missed attack |
| Explanations shown to users | Non-technical readers trust them; a planted instruction ("call the helpdesk on …") reaches them through it |
| Audit log | The only record of who revealed an identity or regenerated an explanation |
| Accounts, `JWT_SECRET` | Whoever holds them has a role's powers |
| Model artefacts (`models/`), ATT&CK knowledge base | Tampering changes every later detection or explanation |
| Availability of the LLM | One local GPU; easy to exhaust |

## 2. Data flow and trust boundaries

```mermaid
flowchart LR
  subgraph Untrusted["Untrusted input"]
    F[Flow records / uploads]
    T[Free text in logs<br/>attacker-controlled]
  end
  subgraph App["API process (trust boundary 1)"]
    D[Detector + severity<br/>deterministic]
    P[Pseudonymiser<br/>Presidio + regex net]
    V[Output validator<br/>+ template fallback]
  end
  subgraph Model["Local LLM (trust boundary 2: untrusted component)"]
    L[Ollama, localhost:11434<br/>no tools, no write access]
  end
  subgraph Store["PostgreSQL (trust boundary 3)"]
    VA[(Vault: Fernet)]
    AL[(Audit log: append-only,<br/>hash-chained)]
    AX[(Alerts, explanations:<br/>tokens only)]
  end
  U[Users: viewer / analyst / admin<br/>via dashboard or API] -->|JWT| App
  F --> D --> P
  T --> P
  P -->|tokens only| L
  L -->|JSON answer| V
  V --> AX
  P --> VA
  App --> AL
```

The LLM sits inside its own boundary because its input contains attacker-written text: its output is
treated like user input (OWASP Top 10 for LLM Applications 2025, LLM01 and LLM05).

## 3. Threats and mitigations

### S — Spoofing

| Threat | Mitigation (code) | Evidence | Residual |
|---|---|---|---|
| Forged or tampered JWT; another algorithm (`alg: none`, HS512) | HS256 only; `sub`, `role`, `iss`, `aud`, `iat`, `exp`, `jti` required and verified; secret ≥ 32 bytes, placeholder refused (`api/auth.py`) | `tests/api/test_auth.py` | Shared-secret HS256: anyone with `JWT_SECRET` can mint tokens. RS256 with a key service in production |
| Stolen token reused | 20-minute lifetime; role and enabled flag re-checked in the database on every request, so a disabled or demoted user is cut off at once (`api/deps.py`) | `tests/api/test_auth.py`, `tests/ui/` (signed out on next click) | No revocation list for a stolen token of a still-active user before expiry |
| Password guessing / username enumeration | Argon2id (pwdlib); 12-character minimum; dummy-hash verify for unknown users; one generic error; 5 logins/min per address (SlowAPI) | `tests/api/test_auth.py` | All dashboard logins share the UI container's address, so they share the limit; a proxy passing the client address is needed in deployment |

### T — Tampering

| Threat | Mitigation (code) | Evidence | Residual |
|---|---|---|---|
| **Prompt injection** through log text: change the label, downgrade severity, plant a link, phone number or credential request | Detection and severity are deterministic and never come from the LLM. Untrusted text is sanitised, length-capped (300 chars), secrets scrubbed, delimiters neutralised (`explain/payload.py`). The output validator has 10 checks: schema, technique in the permitted list, severity echo, no label override, every indicator present in the input, evidence values and directions, attacker/victim roles, injection patterns (URLs, code, credentials, phone numbers, prompt leaks), echo of untrusted text, lengths (`explain/validator.py`). On failure: one retry, then the deterministic template | 54-case suite (`tests/injection/cases.yaml`): worst-case model 44/48 → **0/48**, local model 3/48 → **0/48**, 0/6 clean alerts rejected (`reports/injection_*.md`); runs in CI | A harmless persona quirk cannot be told from good text by patterns; the validator checks facts, not reasoning (see §4) |
| Editing or deleting audit entries | Trigger refuses UPDATE/DELETE; the app's database role has INSERT/SELECT only; entries hash-chained, `ae audit-verify` / `GET /audit/verify` recompute the chain (`api/audit.py`, `migrations/`) | `tests/api/test_audit.py`, `tests/api/test_migrations.py` (PostgreSQL in CI) | The schema owner can drop the trigger; an off-host copy of the chain head (e.g. to a SIEM) would detect that |
| Tampered model files or ATT&CK data | ATT&CK v20.1 pinned and SHA-256-checked on download; mapping verified against the release (`explain/attack_kb.py`). Model files are produced locally by the pipeline, not downloaded | `tests/unit/test_attack_kb.py` | Model files are joblib/pickle and unsigned: loading a swapped file runs its code. Sign and verify artefacts in deployment |
| Poisoned training data / mislabelled flows | Public dataset; known CIC-IDS2017 errors documented; duplicates dropped before splitting (`data/etl.py`, `docs/data_card.md`) | `reports/etl_stats.json` | Label errors in the source remain (Engelen et al. 2021); not re-labelled here |
| Malicious dependency | `uv.lock` pinned; pip-audit, Bandit and Gitleaks in CI; Ruff via the locked version | CI job; `make security` | Typosquat or compromised maintainer before an advisory exists |

### R — Repudiation

| Threat | Mitigation | Evidence | Residual |
|---|---|---|---|
| An analyst denies revealing an identity or regenerating an explanation | Every reveal (`alert.reveal`, with the tokens revealed, never the values), explain call (prompt hash, model, validator result), login (success and failure), detect run, user change and audit read is logged with user, role and time (`api/audit.py`). The dashboard fetches a reveal once, so one click is one entry | `tests/api/test_audit.py`, `tests/ui/test_dashboard.py` | Shared accounts would defeat this; one account per person is a policy, not enforced |

### I — Information disclosure

| Threat | Mitigation | Evidence | Residual |
|---|---|---|---|
| Identities sent to an LLM provider | Local model only (Ollama on the host); the LLM gets a minimised payload (`schemas.LLM_FIELDS`) with every identifier replaced by a stable token, and free text redacted by Presidio plus inventory deny-lists plus a regex safety net (`privacy/pseudonymise.py`) | `reports/privacy_check.md`: 947 planted identifiers incl. evasions, **0 reached the model**; Hypothesis fuzzing; payload test in CI | Presidio misses unseen name formats; the regex net covers IPs and e-mails, deny-lists cover the inventory, not arbitrary free-text names |
| Vault or database leak | Real values only in the vault, Fernet-encrypted; key from the environment, rotation by `ae vault-rotate`; blind HMAC index for lookups; alerts, explanations and audit store tokens only (`privacy/vault.py`) | `tests/unit/test_vault.py`; API tests check no identifier is stored outside the vault | Key in an environment variable, not an HSM or KMS |
| A viewer or admin sees identities | Reveal is analyst-only and audited; admins manage users but get neither reveal nor the analyst view (separation of duties) (`api/routes/alerts.py`) | `tests/api/test_roles.py`: every route × anonymous + 3 roles; a new route without a permission entry fails CI | — |
| Explanation turned into a tracking pixel or link | Model text is escaped in the dashboard, HTML never enabled; URLs rejected by the validator; CSP `default-src 'none'` on API responses (`ui/dashboard.py`, `api/main.py`) | `tests/ui/`, `tests/unit/test_validator.py` | — |
| Over-retention | `ae retention --days N` (default 30) deletes alerts and explanations and shreds vault entries nothing refers to (`api/retention.py`) | `tests/api/test_audit.py` | Must be scheduled (cron or a container) in deployment |
| Secrets committed | `.env` git-ignored, `.env.example` placeholders refused at start-up; Gitleaks in pre-commit and CI | CI | — |

### D — Denial of service

| Threat | Mitigation | Evidence | Residual |
|---|---|---|---|
| Flooding `/explain` to exhaust the GPU | 10/min per address; one LLM call at a time, else 503 with `Retry-After`; Ollama timeout; template fallback keeps the system answering (`api/routes/alerts.py`) | `tests/api/test_alerts.py` | Per-address limits only |
| Huge uploads or texts | 5 MB request cap, 1,000 flows per request, 30 detect calls/min; untrusted fields cut to 300 chars, stored raw answers to 20 KB | `tests/api/test_detect.py`, injection flood cases | — |

### E — Elevation of privilege

| Threat | Mitigation | Evidence | Residual |
|---|---|---|---|
| Viewer calls analyst or admin endpoints | `require_role(...)` dependency on every route; permission table tested for every route and role, positive and negative | `tests/api/test_roles.py` | — |
| LLM acts beyond explaining (excessive agency) | The LLM has no tools, no network access from the app's side, no database access; it returns one JSON object that is validated and then stored by deterministic code | Design; `explain/explainer.py` | — |
| The last admin removed, locking everyone out | Refused by the API | `tests/api/test_audit.py` | — |

## 4. LLM-specific risks (OWASP Top 10 for LLM Applications, 2025)

| OWASP | Here | Status |
|---|---|---|
| LLM01 Prompt injection | Attacker text in logs | Mitigated: delimiting + validator + template; measured 0/48 |
| LLM02 Sensitive information disclosure | Identities in prompts | Mitigated: pseudonymisation; the model never has the real values, so it cannot leak them |
| LLM03 Supply chain | Model weights from Ollama's registry | Partly: model and digest recorded with every explanation; weights not independently verified |
| LLM05 Improper output handling | Explanation rendered in a browser | Mitigated: escaped, no HTML, URLs rejected |
| LLM06 Excessive agency | — | Not applicable by design: no tools |
| LLM07 System prompt leakage | Prompt is public in the repo | Accepted: it holds no secrets; leaks are still blocked by the validator |
| LLM09 Misinformation | Wrong reasoning that passes fact checks (e.g. a Bot alert told to "check if any login worked"; self-contradicting false-positive note, Day 13 screenshots) | **Residual.** Facts are checked; reasoning is not. Measured by the human rating and stated in the report |
| LLM10 Unbounded consumption | GPU exhaustion | Mitigated: rate limit, one call at a time, timeouts |

## 5. Out of scope

Adversarial evasion of the detector (crafting flows that look benign: the cross-day test shows how
far detection generalises), host and network hardening, TLS termination, physical security, and
insider threats from the database owner beyond what the hash chain detects.
