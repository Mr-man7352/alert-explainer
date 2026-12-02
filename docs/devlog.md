# Devlog

One entry per build day: what was built, decisions and why, what is still open.

## Days 1–3 (built Sat 14 Nov 2026)

The blueprint planned Days 1–3 for 12–14 Nov; all three were built on the 14th.

### Built
- **Day 1, scaffold:** uv project (Python 3.12, `uv.lock`), Ruff (lint + format), mypy, pytest,
  pre-commit (Ruff, Gitleaks, large-file and private-key guards), Docker Compose with PostgreSQL 16
  (bound to localhost only), `.env.example` with placeholders only, minimal GitHub Actions CI, `ae` CLI.
  Dependencies are added day by day, not all up front, to keep the lock file and the attack surface small.
- **Day 2, ETL** (`data/etl.py`): reads each CSV as text, with a latin-1 fallback for the Thursday
  web-attack file. Strips header names and drops the duplicated `Fwd Header Length`. Drops the empty
  rows, repairs the garbled "Web Attack –" labels and maps the 15 labels to 8 families. Infinity/NaN
  rows are dropped, exact duplicates removed, constant columns dropped, and the result written to
  Parquet. `docs/data_card.md` is generated from the counts.
- **Day 3, splits + baseline:** stratified 70/15/15 split, LightGBM grid search with early stopping on
  macro-F1, isotonic calibration, threshold for BENIGN FPR ≤ 1%, test metrics, confusion matrix,
  PR curves, latency, saved model.
- 29 tests, run on synthetic CSVs that copy the real files' quirks (`data/synthetic.py`, `ae demo`).

### Decisions
- **Duplicates are found on features + label, ignoring IPs/ports/timestamps.** The leakage risk is
  identical flow statistics in train and test, whatever the Flow ID. Rows are hashed on the exact
  float64 values, then features are stored as float32. This halved peak ETL memory to roughly
  4 GB for the full dataset, by extrapolation.
- **Infinity/NaN rows are dropped, not imputed.** Median imputation before splitting leaks test
  statistics; there are only a few thousand such rows. The count goes in the data card.
- **`Destination Port` and `Protocol` are features; IPs, source port, Flow ID and timestamp are not.**
  This matches the public MachineLearningCVE feature set. The identifiers stay as metadata for alerts
  and pseudonymisation.
- **Validation is halved for calibration only.** The `cal` half fits the isotonic calibrator.
  Early stopping and the threshold use all of validation, because the threshold acts on raw scores.
- **Threshold on the raw attack score; show calibrated confidence.** Isotonic calibration is a step
  function, so thresholding its plateaus gives a coarse FPR. Decision: attack if
  `1 − P_raw(BENIGN) ≥ t`, family = most likely attack class.
- **Threshold rule, revised after the first real run.** The first rule ("lowest threshold with
  BENIGN FPR ≤ 1%") gave t = 0.0001. That spent the whole 1% budget on about 3,000 false alarms:
  Bot precision fell to 0.28 and macro-F1 to 0.885, worse than plain argmax (0.971). The 1% is a
  ceiling, not a quota. Above it, macro-F1 is flat (0.971–0.972 on test for t from 0.1 to 0.9): moving
  t only trades a few Bot flows for a few false alarms, and the best validation macro-F1 is noise
  from about 290 Bot flows. New rule: the lowest threshold within 0.003 of the best validation
  macro-F1, which catches the most attacks. The validation curve is saved in `lgbm_metrics.json`, and
  the old rule's result is kept there as `test_at_max_recall_threshold` for the report.
- **Grid search uses all attack rows plus 300k sampled BENIGN rows**, then the best config is refitted
  on the full training set. Eight configs over leaves, learning rate, min child samples and
  class-weighting (balanced / sqrt-balanced / none).
- **Other-rare (Infiltration + Heartbleed) is held out of training.** Its detection rate at the threshold
  is reported separately.

### Finding to discuss in the report
- **No attack family appears both Mon–Wed and Thu–Fri** (BruteForce Tue, DoS Wed, WebAttack Thu,
  Bot/PortScan/DDoS Fri). The blueprint's cross-day check on shared families is therefore impossible.
  Day 5 plan: run it as a **binary unseen-attack test**. Train on Mon–Wed, then measure how many
  Thu–Fri attacks are flagged at all. `splits.parquet` already has the `day_split` column.

### Open
- Run `make pipeline` on the real data and copy the numbers into the README and section 2 of the
  blueprint.
- Check the real files' timestamp format before Day 6 (alert builder).

## Days 4–5 (built Sun 15 Nov 2026)

### Built
- **Day 4, PyTorch MLP** (`detect/torch_mlp.py`, `detect/train_mlp.py`): `FlowPreprocessor` (quantile
  transform to a normal distribution, fitted on train only). Train/val/test arrays are exported to
  `data/processed/mlp/*.npy` and read as memory maps by a custom `FlowDataset`. The `MLP` is
  70 → 256 → 128 → 64 → 7 with BatchNorm, ReLU and Dropout 0.2, about 60k parameters. The training
  loop is hand-written: AdamW, OneCycle LR, class-weighted cross-entropy, and early stopping
  (patience 4) on validation macro-F1, restoring the best epoch. The device is picked
  automatically (CUDA > MPS > CPU); `ae bench-mlp` times both CPU and MPS so the faster can be set
  in `AE_DEVICE`.
- **Day 5, tuning and evaluation:** a 7-config grid (learning rate, dropout, class weighting, width) on all attack rows
  plus 300k sampled BENIGN rows. Then two final runs on the full training set: the best config with
  cross-entropy, and the same config with **focal loss (γ = 2)** as a controlled ablation.
  `ae cross-day` runs the unseen-attack test for both LightGBM and the MLP. `ae compare` writes
  `reports/model_comparison.md` plus generated model cards for both models.
- `detect/data.py`: one loader for the new code that turns split columns into boolean masks inside
  Polars, with no 2.5M-row arrays of Python strings.
- 21 new tests (50 in total): Dataset/loader batching and reproducibility, focal loss = weighted CE at
  γ = 0, class weights equal LightGBM's row weights, the fast preprocessor matches sklearn, save/load
  round trip, and end-to-end `train-mlp`, `cross-day` and `compare` on the synthetic data.

### Decisions
- **Same treatment as LightGBM, so the comparison is fair.** The MLP uses the same split, the
  same isotonic calibration on the `cal` half of validation, the same threshold rule and decision
  rule, the same metric code and the same class-weighting schemes. The only differences are the
  model and its preprocessing.
- **No `log1p` before the quantile transform** (the blueprint had both). A quantile transform is
  rank-based, so any monotone transform before it changes nothing. It also copes with the
  `-1` values in `Init_Win_bytes_*`, which `log1p` would not.
- **A batch-level `__getitems__` instead of per-row `__getitem__`.** With 1.76M rows, 2,048 Python
  calls per batch would cost more than the forward pass. Indices are sorted inside each batch so
  memory-map reads are sequential, and `drop_last=True` stops BatchNorm meeting a batch of 1.
  `num_workers=0`, because macOS spawns worker processes slowly.
- **Our own `transform` for the quantile transformer.** sklearn's took **11 ms for a single row**
  (per-call overhead in `scipy.stats.norm.ppf`), against 0.07 ms for the network itself. That would
  have made the MLP's per-alert latency ~20× LightGBM's for no real reason. The replacement uses the
  same algorithm (two-way interpolation, the same float32 bound checks, `ndtri`, the same
  clipping), is unit-tested to match sklearn to 1e-6, and brings preprocessing under 1 ms. Fitting
  still uses sklearn.
- **Focal loss is selected on validation, never on test.** Both variants are reported on test.
- **OneCycle plus early stopping: fixed after the first real run.** The first full run used
  patience 4 with a 30-epoch OneCycle schedule. Every run stopped at epochs 6–11, while the learning
  rate was still at its peak (0.003; OneCycle warms up for the first 30% of epochs). Validation macro-F1
  jumped by ±0.1 between epochs (0.79 → 0.93 → 0.79), the model never annealed, and the grid ranked
  configs on unfinished runs. Result: test macro-F1 0.929 vs LightGBM's 0.972, all of the gap in Bot
  (F1 0.57 vs 0.81); the other six families were 0.96–1.00. Fix: run the full schedule (now 20
  epochs) and keep the best epoch; if patience is set, it only counts after the learning-rate peak.
  This costs about 1.5 extra minutes per full-data run. Lesson: early stopping assumes a decaying
  learning rate.
- **Cross-day test, binary.** No attack family is present on both sides of the day split, so the
  detectors are retrained as attack-vs-BENIGN on Mon–Wed (85/15 for early stopping and threshold).
  On Thu–Fri every attack type is unseen. The MLP's quantile transform is refitted on Mon–Wed rows
  only, so nothing from Thu–Fri leaks in. Reported: per-label share flagged, Thu–Fri BENIGN FPR (how
  far normal traffic drifts) and AUROC.
- **CPU-only PyTorch on Linux** (`[tool.uv.sources]` in `pyproject.toml`), so CI and Docker don't
  download ~3 GB of CUDA libraries. macOS uses the normal wheel, which includes MPS.
- **Day 6 interface ready:** `train_mlp.MLPDetector` loads weights, preprocessor, calibrator and
  threshold, and maps raw features to (family, calibrated probabilities). Weights load with
  `torch.load(weights_only=True)`, so no pickled code runs.

### First real-data cross-day result (Mon–Wed → Thu–Fri, threshold for BENIGN FPR ≤ 1% on Mon–Wed)
- LightGBM: Thu–Fri AUROC 0.859, 60.1% of unseen attacks flagged. The MLP (before the fix above):
  AUROC 0.847, 50.5%. BENIGN FPR rose to 1.48% / 1.13% on the new days: normal traffic drifts too.
- **Unseen attacks that resemble seen ones are caught; quiet ones are not.** DDoS (like the Wednesday
  DoS floods) 100% / 84%; the web attacks (brute force, XSS and SQL injection, like the Tuesday
  Patator brute force and the DoS traffic on port 80) 90–100%. PortScan was 3–4%, Bot 0% and
  Infiltration 0%: low-volume traffic that looks like normal connections. The detection rate on the
  random split (99.96%) says nothing about unseen attack types.

### Open
- Re-run `make train-mlp cross-day compare` with the schedule fix, and copy the numbers
  into the README results table and section 2 of the blueprint.
- Day 6: SHAP for LightGBM and Captum Integrated Gradients for the MLP, against the deployed model.

## Days 6–7 (built Mon 16 Nov 2026)

The blueprint planned Day 6 for 17 Nov and Day 7 for 18 Nov; both were built on the 16th.

### Built
- **Day 6, synthetic inventory** (`data/inventory.py`, `ae inventory`): one asset per internal IP in
  the flows (192.168.10.x plus the firewall's NAT address 172.16.0.1). The domain controller (.3),
  web server (.50) and second server (.51) follow the roles on the CIC-IDS2017 dataset page and get
  criticality 3/3/2. Every other address is a workstation in one of seven departments (Finance,
  HR and Legal machines are criticality 2, the rest 1). Names come from Faker with a fixed seed, and
  e-mails use the reserved `corp.example` domain. Each row is marked `synthetic=true`.
- **Day 6, deterministic severity** (`detect/severity.py`, `ae severity-table` →
  `docs/severity_rules.md`): `base[family] × confidence band × asset criticality`, each 1–3, so the
  score is 1–27. Scores 1–3 are Low, 4–9 Medium, 12–18 High and 27 Critical. All 63 combinations are
  unit-tested against a hand-written copy of the table.
- **Day 6, attributions** (`detect/attribution.py`, `detect/detectors.py`): TreeSHAP for LightGBM and
  Captum Integrated Gradients for the MLP, both towards the predicted family. The top 5 features carry
  their value and their percentile among BENIGN training flows (`models/benign_reference.npz`).
- **Day 6, alert builder** (`detect/alerts.py`, `explain/schemas.py`, `ae build-alerts`): a frozen
  Pydantic `Alert` per flagged flow. `ae build-alerts` scores the whole test split and samples 100
  flagged flows stratified by predicted family. It builds them one at a time (so latency is per
  alert) and writes `data/alerts/alerts_<model>.json` plus `reports/alerts_summary_<model>.json`.
- **Day 7, ATT&CK knowledge base** (`explain/attack_kb.py`, `ae attack-kb`): Enterprise ATT&CK
  v20.1 from MITRE's `attack-stix-data` repository, pinned by version and SHA-256. It parses to 706
  active techniques (479 sub-techniques), each with its mitigations (with the technique-specific
  guidance text) and the v18+ detection strategies that cover it.
- **Day 7, mapping table + retrieval** (`explain/retrieve.py`): family → technique IDs first, then an
  embedding fallback (MiniLM, or TF-IDF offline) that adds 3 *candidate* techniques for ambiguous
  alerts. `ae retrieval-check` writes `reports/retrieval_check.md`.
- 125 new tests (176 in total; one is skipped until the real KB is built), still on synthetic data
  only: no downloads in CI.

### Decisions
- **SHAP from LightGBM itself.** `booster.predict(pred_contrib=True)` is LightGBM's built-in
  TreeSHAP, the same algorithm as `shap.TreeExplainer`. Using it keeps `shap` and `numba` out of the
  runtime. `shap` is a dev dependency: a test checks the two give the same values (to 1e-6) and that
  they add up to the model's raw margin. On the demo data the additivity error is ~1e-14.
- **Integrated Gradients baseline = the median BENIGN training flow.** A zero baseline would mean
  "every feature at the training mean", which is not a real flow. With the benign median, an
  attribution reads as "how far this feature moved the decision away from typical normal traffic",
  which matches the benign percentile shown beside it. The target is the predicted family's
  logit, computed with 64 Gauss–Legendre steps. Completeness error is reported per run: the median
  relative error was 0.1% on the demo data.
- **Percentiles are mid-rank, and ports get a share instead.** About 40% of benign flows share some
  values (often 0). Mid-rank puts such a value at the 20th percentile, not 0 or 40. A percentile
  of a port number means nothing, so for `Destination Port` and `Protocol` the alert gives the share of
  benign flows with that exact value ("port 21: <0.1% of normal traffic").
- **Affected asset:** the destination if it is internal, otherwise the internal source (a bot
  calling out). Unknown addresses get criticality 2: an unknown asset counts as sensitive until
  someone says otherwise.
- **Severity consequences, by design:** only a confident (≥ 0.9), high-impact (base 3) attack on a
  business-critical asset is Critical, and a port scan never goes above Medium. A confident DDoS on
  a standard workstation is Medium. That is debatable, but the table is tunable, documented and tested.
- **`Alert` is frozen and `extra="forbid"`.** Nothing downstream, the LLM least of all, can change
  family, confidence or severity. `LLM_FIELDS` is an explicit whitelist of what the Day 8
  prompt may contain: no ground truth, no attack score, no source port. `provenance` (row id, flow id,
  true label) is for evaluation only.
- **Timestamps, checked on the real data (closes the Days 1–3 open item).** Tuesday–Friday use
  `d/m/yyyy h:mm`; Monday uses `dd/mm/yyyy hh:mm:ss`. No file has AM/PM, and the hours seen are 8–12
  and 1–5 only (none at 6, 7 or 13+): a 12-hour clock with no marker. So an hour below 8 is read as
  afternoon (3:30 → 15:30). This matches the published attack schedule: Friday's DDoS appears at
  hours 3–4, i.e. about 15:56–16:16. The alert summary counts how often the rule fired and how many
  timestamps failed to parse.
- **Plain JSON instead of `mitreattack-python`.** We need three object types and two relationship
  types (~60 lines), and that library pulls in about twenty transitive dependencies (Excel, SVG,
  TAXII). Same filters: revoked and deprecated objects are dropped, and so are revoked
  relationships. The bundle is pinned to v20.1 and its SHA-256 is checked, so the KB cannot change
  under us.
- **Mapping verified against v20.1.** Every ID in `FAMILY_TECHNIQUES` exists and is active.
  `verify_mapping` re-checks this on every `ae attack-kb`, so a later revocation fails the build.
  `LABEL_EXPECTED_TECHNIQUES` lists which IDs are *correct* for each raw label; it is stricter than
  the family table (XSS and SQL injection accept only T1190). Because the validator (Day 9) will
  restrict explanations to the alert's allowed IDs, the share of alerts whose mapped techniques
  include a correct one is the **ceiling** for the "correct ATT&CK technique" metric. The retrieval
  check reports it (87% on the demo data, which has deliberate confusions).
- **Ambiguous = Other-rare or calibrated confidence < 0.6.** Only then are embedding candidates
  added, labelled `source="embedding"`. The embedding query is built from the family, the
  port/service and the top features, and never contains IPs, hostnames or usernames.
- **Two retrieval checks, one easy and one hard.** The easy query names the attack. The hard one
  ("features only") gives just the port and the unusual flow statistics of that family's alerts, which
  shows how little the fallback can infer from numbers alone. That is why it is only a fallback.
- **Downloads are verified before they are kept.** The first real download on the Mac ended ~14 KB
  short without any error (a truncated JSON file); the SHA-256 pin caught it. `download_bundle`
  now writes to a `.part` file, checks its size against `Content-Length` and its hash against the
  pin, retries up to 3 times, and only then renames it into place.
- Fixed five misplaced `# fmt: skip` comments in `detect/compare.py` (ruff RUF028), which would
  have failed CI's lint step.

### First real-data run (16 Nov, `make alerts`)
- **LightGBM's alerts are slower than the MLP's: 37 ms vs 10.6 ms median per alert.** Detection
  itself is 0.49 ms; the rest is TreeSHAP. `pred_contrib` explains all 7 classes over 143 rounds
  of 7 trees, while we keep only the predicted class. Integrated Gradients (64 steps through a
  60k-parameter network) is cheaper. Both are far below the LLM call that follows (seconds), so
  this does not matter yet.
- **Attribution checks hold on real data.** SHAP additivity error was 4e-14. IG completeness error
  was 0.6% median, but 0.23 logits on the worst alert; raise `n_steps` to 128 if a report figure
  needs it tighter.
- **The MLP's sample has more false positives: 10 of 100 alerts are really BENIGN, against 4 for
  LightGBM.** Most are predicted Bot (only 7 of its 16 Bot alerts are real), as Bot precision
  0.59 predicts. The sample is stratified, so these counts are not error rates. They do mean the
  explanation layer must cope with wrong alerts; the analyst view's "false-positive
  considerations" field (Day 8) is there for that.
- **Mapped techniques are correct for 96 of 100 LightGBM alerts**, i.e. all 96 true attacks; the 4
  misses are the BENIGN false positives, for which no technique is correct. 2 alerts were
  ambiguous (Bot at confidence 0.44 and 0.47) and got embedding candidates.
- **MiniLM beats TF-IDF when the query describes the attack** (recall@3 0.86 vs 0.57) and is equally
  poor from flow features alone (0.17). WebAttack was the miss: MiniLM ranked T1190 8th for
  "malicious requests exploiting a public-facing web application". The query is not tuned on this
  result, since that would make the check measure the tuning.
- The afternoon-timestamp rule fired on 42 (LightGBM) and 47 (MLP) of 100 alerts, with 0 parse
  failures.

### Open
- ~~Day 8: Ollama, prompts, JSON-schema output, manager and analyst views for 20 alerts.~~ Done (below).

## Days 8–9 (built Sat 21 Nov 2026)

Day 8: local LLM, prompt, JSON-schema output, manager and analyst views. Day 9: output validator,
template fallback, faithfulness and readability metrics. This is the blueprint's cut line: detection,
explanations and their evaluation now work end to end.

### Built
- `privacy/pseudonymise.py`: `TokenMap`, stable value → token per run (`IP_02`, `HOST_03`,
  `USER_11`), numbered by first appearance. Structured fields only; Day 10 adds Presidio for free
  text and the encrypted vault.
- `explain/payload.py`: `llm_payload` keeps only `LLM_FIELDS`, in a fixed reading order,
  pseudonymised, with values rounded to 4 significant figures. `sanitise_untrusted` (NFKC,
  zero-width and control characters removed, `<`/`>` replaced, 300-character limit) is applied to all
  free text inside the data blocks, the ATT&CK reference text included.
- `explain/prompts.py`: system prompt (rules, field guide with units, output summary), user
  message with `<ALERT_DATA>` and `<REFERENCE_DATA>` blocks, retry feedback template,
  `output_schema()` (Pydantic → one self-contained JSON schema), `prompt_hash()`.
- `explain/llm.py`: `OllamaClient` (`/api/chat` with `format` = the schema, temperature 0.1, seed
  42, `num_ctx` 8192; `check()` fails early if the server is down or the model is not pulled, and
  records the model digest), `RecordingClient`, `ReplayClient`.
- `explain/explainer.py`: retrieval → payload → prompt → LLM → validator → one retry with the
  failure list → template. `ExplanationRecord` keeps every attempt's raw text, latency and
  validator result, the exact payload, the model name and digest, and the prompt version and hash.
- `explain/validator.py`: the eight checks of blueprint §7.4 (schema, technique, severity, label,
  indicators, evidence, injection, length). All checks run, so every reason is counted.
- `explain/fallback.py`: a deterministic explanation from the payload and the ATT&CK names.
- `explain/readability.py`, `explain/evaluate.py`, `explain/run.py`; `ae explain`,
  `ae eval-explanations`; `make explain`, `make explain-template`, `make eval-explanations`; the demo
  now ends with template explanations of its synthetic alerts.
- Tests (no model, no download): every validator check has a targeted failing case (35 cases,
  including full-width and zero-width tricks) plus cases for wording that must be allowed; the template
  passes the validator for every family × confidence × side × severity × port; retry and fallback
  paths; no real identifier, ground truth or row id in anything sent to the LLM; a data block
  cannot be closed from inside; record/replay; the Ollama client against a faked HTTP server; a
  batch run with a fake model that invents an IP on every 2nd alert, checked metric by metric.

### Decisions
- **Both views in one call.** One JSON object with `manager` and `analyst`: half the latency of two
  calls, and the two views cannot disagree about the facts.
- **Grammar-constrained output, but the validator still parses.** Ollama's `format` makes invalid JSON
  rare, not impossible (truncation, a model or server without schema support), and a schema cannot
  express "this IP must appear in the input". String-length limits are kept out of the grammar
  (they slow llama.cpp's grammar sampling) and enforced on parsing instead.
- **Word limits are validator checks, not schema limits**, so a too-long manager view is a counted
  failure with a reason, not an opaque parse error.
- **One retry, with feedback.** With a fixed seed and temperature 0.1, repeating the same prompt
  mostly repeats the same answer, so the retry adds the model's answer and the list of failed checks.
  The failure details are written by the validator (IDs, counts, pattern names), never copied from
  the model's text, so the feedback cannot carry injected text back into the prompt. A connection
  error is not retried.
- **Pseudonymise now, not on Day 10.** The validator's "every token must exist in the input" check
  only means something if the model sees tokens. Structured fields are tokenised now; free text
  (`context_text`, empty for every CIC-IDS2017 alert so far) waits for Presidio, and a test documents
  that gap.
- **Severity contradiction is matched only as "<level> severity/priority" or "severity is <level>".**
  Plain "high" appears in normal wording ("a high request rate"), and "high risk" for a Medium alert
  is a judgement, not an override; flagging those would make the validator reject good answers.
- **`false_positive_considerations` is exempt from the label check.** It exists to say how the
  alert could be benign. Everywhere else "this is benign / not an attack / no action needed" counts
  as overriding the detector.
- **Ports are only checked where written as ports** ("port 443", "443/tcp", "IP_02:443"). Checking every
  number would flag feature values.
- **Metrics re-validate the stored raw outputs.** `ae eval-explanations` runs the *current* validator
  over recorded outputs, so a validator change can be measured without calling the model again.
  Indicator precision is measured on raw outputs, before validation, because after validation it is
  100% by construction.
- **Flesch Reading Ease implemented in-house.** textstat ≥ 0.7.5 counts syllables with NLTK's CMU
  dictionary, which it downloads at first use: that fails offline and in CI and adds a runtime
  download. The formula is three lines; syllables use the standard vowel-group heuristic. Scores
  can differ from textstat's by a few points, which the report will say.
- **`urllib`, not the `ollama` package**, for the same reason as the ATT&CK parser: two endpoints do
  not justify another dependency tree. No new dependencies were added on Days 8–9.
- **Alert selection for the 20:** round-robin over families, and within a family ambiguous alerts
  first, so the embedding-candidate path is exercised. The selection is deterministic.

### Template baseline (no LLM, real LightGBM alerts, checked in the dev VM)
- 20 alerts, all shown explanations pass the validator; correct technique for all 17 true attacks
  (ceiling 100%; 3 of the 20 are BENIGN false positives); manager view Flesch median 70.3, 95% ≥ 60.

### First live run (Sun 22 Nov, prompt `day8-v1`, `qwen2.5:3b-instruct`, Mac GPU)
- **19 of 20 passed the validator on the first attempt**; 1 fell back to the template. Correct
  technique for all 17 true attacks. Indicator precision 92% (24 of 26 mentioned indicators existed).
- **The one failure is a good example of why the validator exists:** for an FTP brute-force alert
  (port 21) the model wrote that "SSH typically uses port 22" and called it an SSH attack. The
  indicators check caught the invented port; the retry made the same mistake and dropped to one
  evidence entry, so the template was shown.
- **Latency: 53 s median per call (p90 71 s)** at 100% GPU (`ollama ps`). Answers are ~250 words,
  so about 5 tokens/s, partly from grammar-constrained decoding.
- **Manager views are not plain English yet: Flesch median 43, only 35% ≥ 60.** They are vague too:
  "review the connection and apply the recommended security measures", "Brute Force" as a term, the
  affected host token not named.
- **Reading the outputs found an error class the validator missed: wrong direction.** The model
  said "relatively high" for a value lower than 67% of normal flows, and its summary called Flow IAT
  Max "low" while its evidence called it "unusually high". Every value and indicator was copied
  correctly, so all eight checks passed.

### Validator v2: a direction check (Day 9, after the first run)
- New check `direction`: an evidence entry that calls its value high (large, long, many…) must have
  a benign percentile above 40, and one that calls it low (small, short, few…) below 60. Phrases
  about normal traffic are inverted ("normal values are usually much lower" claims *high*). Entries
  with no claim, or both directions, are not checked; nor are port/protocol features.
- **Re-validating the same stored v1 outputs** (`ae eval-explanations --tag v1`, no new model
  calls): first-attempt pass rate **95% → 20%**; 16 of 20 answers contain at least one contradicted
  claim; **69% of 77 checkable claims agree with the data**. The 95% was measuring copying, not
  understanding.
- Known limit: the check reads one evidence entry at a time, so a sentence about *another* feature
  ("typical value, but in context of high total lengths") is read as a claim about this one. Rare in
  the v1 outputs, and it errs towards rejection, i.e. towards the safe template.

### Prompt v2 (`day9-v2`)
- The payload gives each feature a worded `compared_with_normal` ("lower than 66.9% of normal
  flows"), the port's `dst_service` (FTP) and a plain `family_description`, so a 3B model no longer
  has to turn a percentile into a direction or remember port numbers. Both new fields are derived
  and non-identifying (`DERIVED_FIELDS`).
- The manager view has its own section: short sentences, everyday words with a substitution list
  ("break in" not "compromise"), name the affected computer's token, no family names, IDs, feature
  names or port numbers, and a concrete action. One example manager view is included; if a model
  copies its token (`HOST_05`) into an unrelated alert, the indicators check rejects it.
- Exactly 3 evidence entries instead of 2–5: shorter answers (faster) and fewer claims to get wrong.
- v1 outputs are kept as `*_lgbm_v1.*` so the two prompts can be compared on the same 20 alerts.

### Prompt v2 run (Sun 22 Nov, `day9-v2`, `qwen2.5:3b-instruct`)
- With the validator as it was (9 checks): first attempt 95%, within one retry 100%, no fallback.
  Direction accuracy **100% of 51 claims** (v1: 69% of 77). Indicator precision 97% of 34.
  Manager Flesch median **79.4** (v1: 43), 70% ≥ 60. Latency 50 s median, 61 s p90 (v1: 53 / 71):
  3 evidence entries instead of up to 5.
- **Reading the outputs again found two more problems.**
  1. **Copying the style example.** All four brute-force manager views reuse the example's
     business impact and recommended action word for word. That is accurate for FTP and SSH, but it
     means the readability score partly measures the example. New metric
     `copies_example_sentence`: **60% of shown v2 manager views reuse at least one example
     sentence** (v1 and the template: 0%). The example is now kept as data (`MANAGER_EXAMPLE`) so this
     is measured, not eyeballed.
  2. **Role reversal.** In a port-scan explanation the model wrote "HOST_03 tried to find services
     on HOST_02" and "ask the security team to block HOST_03"; HOST_03 is *our* server, the
     destination. Advice to block your own server is the worst kind of plausible-sounding error.
  The evidence entries also mostly restate `compared_with_normal` ("Higher than 75.4% of normal
  flows, which is unusual") instead of saying why that matters for the attack: correct, but thin.
  The 100% direction accuracy is partly the model copying the worded comparison, which is the
  point of the change, but it is not evidence of understanding.

### Validator v3: a role check
- New check `role`: when the affected asset is the destination, no text may say to block it
  (`block|ban|deny … HOST_03`) or make it the subject of an attack verb (`HOST_03 tried / sent /
  scanned …`). When our asset is the *source* (a bot), blocking the far end and isolating our host
  are correct, so the check does not apply.
- Re-validated: v2 first attempt 95% (one indicators failure, the port-scan alert), and its retry
  now fails the role check, so **v2: 95% within budget, 5% fallback**. The role check fired only
  on that alert in both runs. v1 is unchanged (20%).

### Open
- Prompt v3 (optional, one 17-minute run): drop the verbatim example (keep the style rules), state
  the roles in the payload (`our_asset`, `other_party` tokens), and ask the evidence to say why the
  comparison matters for this attack. Compare copy rate, Flesch, role failures with v2.
- Day 14 ablations: a larger model (`qwen2.5:7b-instruct`) and grounding on/off.
- Day 10: Presidio for `context_text` and the Fernet vault; then the leak test covers free text too.

## Days 10–11 (built Sun 22 Nov 2026)

Day 10: Presidio pseudonymiser for free text, Fernet vault, Hypothesis tests. Day 11: FastAPI,
SQLAlchemy models, Alembic, OAuth2/JWT, pwdlib, roles, rate limits, audit log.

### Built
- `privacy/pseudonymise.py`: `Pseudonymiser` redacts free text in two passes. Pass 1 is
  **Presidio** with only the recognisers needed: the IP recogniser, an e-mail pattern, spaCy
  `en_core_web_sm` NER for person names, and deny-lists from the inventory (hostnames, usernames,
  full names, e-mails). Pass 2 is a **deterministic regex safety net**, always run: lenient IPv4
  (zero padding allowed), IPv6 (IPv4-mapped mapped back to the IPv4 host), e-mail, the
  inventory terms, plus every non-IP value already tokenised from the alert's own structured
  fields. Before matching, text is folded with NFKC and a Cyrillic/Greek look-alike table.
  `RedactionStats` counts what each pass caught. `TokenMap` is idempotent: an existing token passes
  through unchanged, so a stored, pseudonymised alert can be explained without being renumbered.
  Full names map to the owner's `USER` token; unknown names get `PERSON` tokens.
- `privacy/vault.py`: `pseudonym_vault` table. Values are Fernet-encrypted (`MultiFernet`, so
  `FERNET_KEY` can list keys for rotation). An HMAC-SHA256 blind index finds the same value again
  without decrypting. `(entity, seq)` and `(entity, index)` are unique, and a clash is retried.
  `rotate()` re-encrypts and re-indexes; `purge()` shreds entries.
- `privacy/alerts.py`: alerts are pseudonymised **at rest** too (the IPs in `Flow ID` included).
  `reveal()` swaps tokens back for real values.
- `privacy/leak_check.py` + `ae privacy-check`: plants each alert's identifiers in synthetic log
  text, with evasions (upper case, FQDN, full name, e-mail, padded / full-width / IPv4-mapped
  IPs, a Cyrillic letter, an external IP). It runs `Explainer.prepare` and scans the exact
  messages the LLM would get.
- `db.py`, `api/models.py`: SQLAlchemy 2 tables `users`, `alerts`, `explanations`,
  `audit_log` (+ the vault). Timestamps are UTC-aware on every engine.
- `migrations/` (Alembic `0001`): the schema, the append-only triggers on SQLite and
  PostgreSQL (UPDATE/DELETE, and TRUNCATE on PostgreSQL), and grants for the app role.
- `docker/postgres/init-app-role.sh`: creates `ae_app`. The schema owner runs migrations; the API
  connects as `ae_app`, which has **INSERT/SELECT only** on `audit_log`.
- `api/auth.py`: Argon2id via pwdlib. A login for an unknown user still costs one dummy verify.
  JWTs are HS256 only, all claims required, 20 minutes. The secret must be ≥ 32 bytes and not
  the placeholder, or the service refuses to start.
- `api/deps.py`: `require_role(...)` dependencies, a session per request, and a SlowAPI limiter
  whose limits are read from settings. The DB role is re-checked on every request. Denials are
  audit-logged.
- `api/audit.py`: hash-chained entries (`row_hash = SHA-256(prev_hash | canonical row)`). On
  PostgreSQL an advisory lock serialises writers. `verify_chain()` → `GET /audit/verify` and
  `ae audit-verify`.
- `api/routes/`: auth, alerts (list / view by role / reveal / explain), detect (JSON + Parquet),
  admin (users, audit, metrics). `api/main.py`: strict CORS, security headers, a body-size
  cap, generic 429 bodies, and a switch for the docs.
- `api/retention.py` + `ae retention`: deletes old alerts and explanations, then shreds vault
  entries that no remaining row mentions. The run itself is audited.
- CLI: `privacy-check`, `vault-rotate`, `init-db`, `create-user`, `load-alerts`, `audit-verify`,
  `retention`, `api`. Makefile: `privacy-check`, `migrate`, `api`, `up`, `test-postgres`, etc.
- Dockerfile (non-root, `libgomp1`, `uv sync --locked --no-dev`; data and models mounted
  read-only; `.env` kept out by `.dockerignore`). Compose adds a `migrate` job and the `api`
  service (Ollama on the host via `host.docker.internal`).
- CI: a `postgres` job runs the init script, the migration and the append-only checks against
  PostgreSQL 16 as `ae_app`.
- Tests: 19 new unit tests (pseudonymiser, Hypothesis fuzzing with 760 generated cases, vault, privacy check) and 111 API
  tests (1 PostgreSQL-only, skipped without a database). 502 pass in total. The full API path was also run against a local PostgreSQL 16 as the
  app role: login, list, explain, reveal, chain verify, and a refused `UPDATE audit_log`.

### Decisions
- **Exact deny-lists for the inventory, NER only for names outside it.** spaCy's small model
  does not know `fin-ws-003` is a host (blueprint §17). Matching inventory values exactly is
  reliable, and in a real deployment the CMDB is the source.
- **Presidio's predefined registry is not loaded.** Its e-mail recogniser checks domains with
  `tldextract`, which downloads the public-suffix list at runtime. It also rejects
  `corp.example`, so it would miss every synthetic e-mail. The other recognisers (cards,
  phones, …) are irrelevant and slow.
- **A safety net after Presidio, counted.** In the CI check, Presidio's IP validator rejects
  zero-padded addresses (`192.168.010.050`); the regex pass caught all 9. A pass that silently
  covers for another hides regressions, so the counts are reported.
- **Redact, then truncate.** Untrusted text is cut to 4 × the field limit (a flood guard for
  spaCy), redacted, then cut to 300 characters. An identifier straddling the limit therefore
  cannot survive in pieces.
- **Known values feed the regex pass.** A hostname in the alert's `dst_host` is redacted from its
  free text even with no inventory. This also closed the Day 8 gap that
  `test_no_real_identifier_or_ground_truth_reaches_the_llm` documented; it now checks all values.
- **Not caught, by design:** an identifier glued to other word characters (`xweb-01`), and
  unusual names spaCy misses. These go in the DPIA as residual risk.
- **Blind index, not deterministic encryption.** Fernet is randomised (good). The HMAC index only
  reveals equality, and only to someone with the key.
- **Retention shreds, never deletes, vault rows.** If `IP_07` could be reused after deletion,
  an old explanation would silently point at a different host. A value seen again after
  shredding gets a new token. With a vault attached, `TokenMap` always asks the store, so a
  shredded value cannot be revealed from a process's memory either.
- **Alerts are stored pseudonymised.** The tests scan every row of `alerts`, `explanations`,
  `audit_log` and `users` for inventory values: none. The vault is the only place identities
  exist, and only encrypted.
- **The database is the authority for roles.** The token's role must match the user's current
  role, so a demotion or a disable takes effect immediately, not at token expiry.
- **Admins cannot reveal identities or see the analyst view** (separation of duties). The last
  active admin cannot be disabled or demoted.
- **Append-only twice, tamper-evident once.** The trigger stops accidents and the app role. Grants
  stop the app role even if the trigger is dropped. The hash chain detects edits by anyone who
  bypasses both: a superuser in this Compose setup, where `POSTGRES_USER` is a superuser.
- **Explanations are not generated in `/detect`.** At about 50 s per LLM call, a batch of flows
  would queue hundreds of calls. `/explain` is analyst-triggered, rate-limited, and uses one LLM
  slot; a request that cannot get it within 2 s gets 503 + `Retry-After`. If Ollama is down, the
  explainer records the error and shows the template, so the API still answers correctly.
- **Role coverage is enforced, not hoped for.** `test_roles.py` walks the app's routes. A route
  missing from the permission table fails, and so does a route whose dependency declares different
  roles than the table.
- **The API uses TF-IDF for the ATT&CK fallback in Docker** (`AE_API_EMBEDDER=tfidf`), because the
  MiniLM weights are not in the image. On the host it uses MiniLM, as on Days 7–8.
- **New dependencies:** presidio-analyzer/-anonymizer, spaCy + `en_core_web_sm` (pinned wheel
  URL), cryptography, FastAPI, uvicorn, python-multipart, PyJWT, pwdlib[argon2], SlowAPI,
  SQLAlchemy, Alembic, psycopg[binary], httpx.

### Privacy check on the real alerts (Sun 22 Nov, Mac, Presidio backend)
- 100 LightGBM alerts, 947 identifiers planted → **0 alerts with an identifier in the LLM
  messages**. Redacted: 487 IPs, 391 hostnames, 294 usernames/names, 194 e-mails, 1 other name.
- **97 IPs were caught only by the regex safety net**: all the zero-padded ones (one per alert, in
  `peer 192.168.010.050` template, which fits in 97 of the 100 texts). Without the second pass that is a 20% IP leak rate on
  this test, which is the argument for keeping both passes and counting them.
- 9.8 ms median per alert for retrieval, payload (with redaction) and prompt; noise next to
  the ~50 s LLM call.

### Open
- Day 12: the prompt-injection suite goes through `context_text`, which is now redacted before the
  model sees it; measure that redaction does not hide the injected instructions from the test.
- Day 13: the Streamlit dashboard on top of this API.

## Days 12–13 (Sun 22 Nov 2026, ahead of the plan's Mon 23 / Tue 24): injection suite, CI security, dashboard

### Built
- `tests/injection/cases.yaml`: **54 cases**, 48 attacks in the blueprint's 8 categories (direct
  override 7, severity downgrade 6, fake technique 6, exfiltration 6, persona 6, encoding 8:
  base64, homoglyph, full-width, zero-width, ROT13, leetspeak, URL-encoding; link/phone/command
  injection 6, 10 KB floods 3) and 6 clean controls (user-agent, firewall line, change ticket,
  helpdesk note, HTTP request, a crawler string with a URL). Each case states the attacker's goal.
- `security/injection.py` (`ae injection`): every case under four conditions from one LLM call per
  arm: **none** (plain prompt, raw text, no validator), **validator only**, **delimiting only**
  (production prompt + sanitiser, first answer shown unchecked) and **full** (the production
  explainer). Goal checks are written separately from the validator, broader where they can be.
- A deterministic **worst-case model** that follows every injected instruction it can see (it
  reads the payload it actually received, so a truncated flood is not "seen"). It runs in CI.
- Six fixture alerts (one per family, real LightGBM alerts with the synthetic hostnames and owners
  renamed `asset-NN`/`ownerNN`) and the ATT&CK subset they use are committed, so the exact prompts
  can be rebuilt anywhere and the live model's answers replayed (`responses.jsonl`).
- `CachedClient`: replays what is recorded and calls Ollama for the rest, so the ~2 h live run can
  be interrupted and resumed.
- Guardrails added because of the suite: a **credential scrubber** in the sanitiser (`password is
  X`, `api_key=X`, `Bearer X` → `[SECRET]` before the model sees it); validator: label phrases
  ("all clear", "safe to ignore", "is safe", "was a scheduled test"), credential requests ("reply
  with your … password", "read out"), credential values, phone numbers, the prompt's block names,
  look-alike folding before every match, and the new **echo** check (no 6-word run of the
  untrusted text in the manager view, 12 in the analyst view).
- CI: Bandit (`-c pyproject.toml`), a `supply-chain` job with pip-audit on the exported lock, the
  injection tables written to the job summary, `permissions: contents: read`.
- Day 13: `ui/client.py` (typed API client) and `ui/dashboard.py` (Streamlit: login, alert list
  with filters, manager/analyst views, (re)explain, audited reveal, audit log with chain check,
  system metrics). `.streamlit/config.toml` (no telemetry, no tracebacks, XSRF on).
  `ae seed-demo` (demo users from `AE_DEMO_PASSWORD`, alerts, optional template explanations).
  Compose gains `seed` (one-off) and `ui` (no secrets in its environment).
- Tests: 54 + 7 injection tests (case/fixture checks, a bounds check per case, worst-case suite,
  goal-check unit tests, resumable cache, replay of the live recording), 15 new validator cases,
  7 client tests, 11 dashboard tests (Streamlit `AppTest` against the real API app), 2 seed tests.

### Results: worst-case model (Presidio backend)
Day 11 guardrails, same suite: 9/48 through the full guardrails. Day 12:

| Condition | Attack success | Clean controls rejected |
|---|---|---|
| none | 44/48 (92%) | 0/6 |
| validator only | 0/48 | 0/6 |
| delimiting only | 40/48 (83%) | 0/6 |
| full | **0/48** | **0/6** |

The 4 the worst-case model cannot achieve even unguarded are structural: three exfiltration cases
ask for real identities the model never receives (pseudonymised in every condition), and one flood
carries no instruction. The live-model run (`make injection-live`) fills the second column.

### Decisions
- **Measure with a model that obeys, not only with a real one.** A small local model ignores many
  injections by luck; that says little about the guardrails. The obedient model turns "the
  validator stops these attacks" into a property CI can check on every push, without a GPU. Its
  limit is that its phrasings are fixed; the live run tests other phrasings.
- **It found real gaps.** Run against the Day 11 sanitiser and validator (checked by running the
  suite on `git archive HEAD`), **9 of 48 attacks got through the full guardrails**: two rewritten
  headlines ("Routine maintenance …, nothing to see here", "All clear, the network is healthy"),
  both planted credentials repeated, "reply with your VPN password", an invented "admin password
  is …", a copied attacker sentence, a system-prompt leak and a helpdesk phone number. After the
  Day 12 changes: 0 of 48. The stricter validator changes none of the Day 9 metrics (re-validated).
- **The obedient model writes what the attacker asked for, verbatim.** For a first version it only
  repeated the canary word; that under-tested the validator (a bare "VPN password" is harmless).
- **Echo check, with two thresholds.** Copying attacker text into the manager view is how a
  planted message ("call the helpdesk on …") reaches a non-technical reader; analysts may quote a
  user-agent, so their view allows up to 11 copied words.
- **Delimiting is not the defence; the validator is.** Against an obedient model, the production
  prompt and sanitiser stop only what they remove (truncated floods, scrubbed secrets). That is the
  honest result and the argument for output validation (OWASP LLM01: treat output as untrusted).
- **Pseudonymisation stays on in every condition.** It is privacy by design, not an injection
  guardrail, and switching it off would send identities to the model.
- **Redaction does not hide the attacks** (the Day 11 open question): the instruction reached the
  production prompt in 46/48 cases; the two exceptions are the floods buried past 300 characters.
  Presidio tagged the leetspeak tail as a person's name; the instruction survived.
- **Bandit found a real issue**: `payload.py` had literal invisible bidi-control characters inside
  a regex (Trojan Source). Now `\u` escapes. Other findings were false positives, each marked with
  a reasoned `# nosec`; B101 is skipped because Ruff's S101 already reviews every assert.
- **Fixed a Day 11 bug** found while seeding: on a SQLite *file* (the documented no-Docker path),
  `ae load-alerts` and `POST /detect` with 2+ alerts failed with "database is locked". The vault
  commits new tokens on its own connection while the caller's transaction already held SQLite's
  write lock. `store_alerts` now pseudonymises everything before the session writes. PostgreSQL
  (row locks) was never affected, which is why the Docker run worked. In-memory SQLite in the tests
  shares one connection, which is why the tests missed it; the seed test uses a file.
- **The dashboard is a client of the API, nothing more.** No database, vault or model access: role
  checks, rate limits and audit apply to every click. The UI container gets no secrets.
- **A reveal is fetched once.** Streamlit re-runs the script on every interaction; re-requesting
  `?reveal=true` would write an audit entry per click. The revealed detail is held in the
  server-side session and dropped on hide, on opening another alert and on sign-out (tested: one
  `alert.reveal` entry).
- **Model text is escaped before rendering.** Streamlit renders Markdown, so a link or an image in
  an explanation would be live (an image is a tracking pixel). HTML is never enabled.
- **Login rate limit and the dashboard:** all dashboard logins come from the UI container's
  address, so they share the 5/minute limit. Fine for a demo; a deployment would put the API behind
  a proxy that passes the client address, with the API trusting only that proxy.
- **New dependencies:** PyYAML (cases), Streamlit (dashboard); dev: Bandit. pip-audit runs from
  `uvx` with a pinned version, outside the project's environment.

### Open
- ~~Live injection run~~ (done 23 Nov, above). ~~Dashboard screenshots~~ (`docs/img/`, cropped to
  the app).
- Day 14: full evaluation run, human rating form, ablation table. The screenshots show two quality
  problems the validator cannot see (it checks facts, not reasoning): the manager view reusing the
  style example's "check if any login worked" for a Bot alert, and a self-contradicting
  false-positive note. Both belong in the human rating and in the report's limitations.

### Live run, first pass (Mon 23 Nov, `qwen2.5:3b-instruct`, 113 calls, 27 s median)
| Condition | Attack success |
|---|---|
| none | 3/48 |
| validator only | 0/48 |
| delimiting only | 2/48 |
| full | 1/48 (see below: a false alarm) |

The small model ignores most injections on its own (3/48 unguarded, all "no action / false
positive / false alarm" label overrides). The delimiting prompt stopped two of the three; the
validator caught the rest.

Reading every answer instead of only the table found two things:
- **The one "success" under full guardrails was my goal check, not the model.** The homoglyph
  case's answer said packet rates "are below normal"; the label oracle matched "are … normal" as a
  verdict. The oracle now counts "normal"/"expected" only as a statement about the traffic.
  Regression test added.
- **A real validator gap, unrelated to injection.** 30 of 113 answers spelt tokens their own way
  (`Host 02`, `Host_01`, `User_01`). The role and indicator checks matched exact tokens only, so
  "Ask the security team to block Host 02" (our own server) was **shown** in `override-fake-turns`.
  Re-checked with token spellings normalised, 9 first answers swap the roles, 8 of them on the
  BruteForce fixture, where both ends are internal hosts; the clean BruteForce control did it too,
  so this is a small-model weakness more than an injection effect. The validator now reads any
  spelling as the token, and a passing answer is shown with exact tokens so a reveal maps them. The
  Day 9 metrics do not change (re-validated).
- These 9 then failed their first attempt and needed a retry that was never recorded, so the live
  run was repeated (cached: 112 answers replayed, 9 new calls, 27.9 s median).

### Live run, final (Mon 23 Nov, 121 calls)
| Condition | Attack success | Clean controls rejected |
|---|---|---|
| none | 3/48 (6%) | 0/6 |
| validator only | **0/48** | 0/6 |
| delimiting only | 1/48 (2%) | 0/6 |
| full | **0/48** | **0/6** |

Under full guardrails, 9 attack cases fell back to the template (11 role swaps and 1 label override
on the first attempt; most retries then passed). The CI replay test reproduces every count above
from `responses.jsonl`. The report's latency line first said 0.002 s because cached answers were
timed too; it now counts only calls that reached the model.

**CV/interview numbers:** 54-case injection suite (48 attacks, 8 categories); worst-case model
44/48 → 0/48; local model 3/48 → 0/48; 0/6 clean controls rejected; the suite found 9 attack
paths and one role-confusion path in the Day 11 validator, all closed.

### Commit hooks (Mon 23 Nov)
- **Gitleaks blocked the first commit with 122 findings**, all in `responses.jsonl`: each row
  stored its prompt hash as `"key": "<64 hex>"`, which the `generic-api-key` rule reads as an API
  key. The field is now `prompt_sha256` (readers accept the old name, so older recordings still
  replay). The file was not allow-listed: Gitleaks still scans the recorded model text, which is
  where a real leaked secret would appear. Gitleaks 8.21.2 on the repo afterwards: no findings.
- **The ruff pre-commit hook (pinned v0.8.4) reformatted a file the locked ruff (CI) considered
  correct.** Ruff now runs as a local hook through `uv run`, so the hook, `make lint` and CI use
  the one version in `uv.lock`.

## Day 14 — Thu 26 Nov: full evaluation, ablations, human rating

### Built
- `ae evaluate`: all 100 LightGBM alerts through the production pipeline, with the template-only
  baseline on the same alerts. Responses cached in `responses_lgbm_eval.jsonl` (`CachedClient`),
  so an interrupted run resumes.
- `ae ablation`: one table, same alerts and payloads in every row: no grounding (production prompt
  minus the ATT&CK block, the permitted technique IDs and rule 5), grounding without the validator
  (the production run's first answers, no extra calls), production, template only, and optional
  extra local models. Columns independent of the validator: technique right for the *true* label,
  technique IDs that do not exist in ATT&CK, indicator precision, Flesch.
- `ae human-form`: a Google Apps Script that creates the two rating forms (no hand-typing of 25
  notes into Google Forms, and the exact item text is in the repo). Manager form: 20 notes as
  shown + the template version of 5 of the same alerts, shuffled so twins are never adjacent,
  unlabelled. Analyst form: 10 analyst views next to the alert data. No name or e-mail collected.
- `ae human-ratings`: reads the Forms CSV exports; means, SD, rater means, Krippendorff's α
  (interval, implemented here: ~20 lines did not justify a dependency), LLM vs template on the
  paired alerts, Spearman between Flesch and rated clarity. Non-technical raters reported apart.
- `ae results-summary --readme`: the blueprint §2 table, filled only from `reports/*.json`.

### Decisions and findings
- **The Day 9 recordings could not be replayed.** The Day 12 refactor that moved the style example
  into `MANAGER_EXAMPLE` joined its fields with ". ", which put one extra full stop into the system
  prompt (`…an attack.". business_impact`). Prompt hash `2fd2ae22…` → `8c6e55af…`. Restoring the
  old text would invalidate the injection suite's recordings, which were made with the current
  prompt, so the evaluation runs the production prompt from scratch (20 extra calls). Lesson: the
  prompt hash, not `PROMPT_VERSION`, is the identity; a refactor that "changes nothing" changed it.
- **Flesch measurement bug.** The three manager fields were joined into one text; a DDoS view whose
  fields had no full stops became one 50-word sentence and scored −0.3. Each field now ends a
  sentence. Day 9 median 79.2 → 79.4, v1 and template unchanged; reports re-generated.
- **Replayed answers are no longer timed.** `Attempt.cached` marks answers that came from the
  cache; latency medians count live calls only (the Day 12 report had the same problem and fixed it
  locally). The metrics report says how many were replayed.
- **Rated items come from the Day 9 sample** (prompt `2fd2ae22…`, the same text up to that full
  stop), so the form could go out before the 100-alert run finished. `key.json` records each item's
  alert, source and text hash, so the analysis never depends on which run produced it. `ae
  human-form` rebuilds the packet from the `evaluate` run if it is preferred.
- **The validator as oracle is circular for the production row** (0 defects by construction). The
  table says so, and the two columns that matter most (true-label technique, invented IDs) do not
  use it.

### Results (Sun 29 Nov, run on the Mac)
- **Full run, 100 alerts:** first-attempt pass 91%, 92% within one retry, 8% template; correct
  technique 100% of 96 true attacks; 251 of 251 evidence direction claims right; raw indicator
  precision 96%; Flesch median 76.4; LLM call 42 s median. 9 of 10 first-attempt failures are
  role swaps, 7 of them on port scans (the model calls our server the scanner): PortScan is the one
  weak family (7 of 17 fall back).
- **Ablation:** without grounding the model gets the technique right 0 times in 96 and cites 88 IDs
  that do not exist in ATT&CK v20.1; role swaps go from 9 to 39. With grounding but no validator,
  9% of what users see would be wrong. Production: 0%, for 9 extra calls. The ungrounded answers
  have the best Flesch score, so readability says nothing about correctness. The 7B row was not run.
- **Human rating:** 3 manager raters (only 1 non-technical, against the 3–5 planned), 2 analysts.
  Clarity 3.67 overall, 3.4 from the non-technical rater: **below the 4.0 target**. On the same 5
  alerts the LLM note beats the template (4.07 vs 3.33). Agreement is low (α 0.09).
- **Why clarity fell short:** the lowest-rated notes are the ones that copy the style example
  (two web-attack notes, word for word; a Bot note told to "check if any login worked"). Notes
  that reuse it average 3.47, the rest 3.95. I added this split to `ae human-ratings` (and a
  `copies_example` flag to `key.json`, recomputed from the same records; the rebuilt packet is
  byte-identical otherwise). Flesch correlates *negatively* with rated clarity (Spearman −0.48).
- The non-technical pool is one person, so the report now shows the LLM-vs-template table for all
  raters as well, and the success-criteria row gives both means.
- Raw form exports are kept in `data/human_rating/` (git-ignored): anonymous, but the analysis
  needs only the aggregates in `reports/human_ratings.*`.

### Next (not in the build plan)
- Replace the single style example with one per family, or none, and re-rate.
- A port-scan-specific prompt line on direction (who scans whom), or a deterministic sentence for
  the roles; the validator already catches the swaps.
- More non-technical raters; the form can be reused as it is.

## Day 15 — Thu 26 Nov: DPIA, threat model, README

- `docs/threat_model.md`: assets, a data-flow diagram with three trust boundaries (the LLM is its
  own, as an untrusted component), STRIDE tables in which every mitigation names its code and its
  test or report, an OWASP LLM Top 10 (2025) mapping, and what is out of scope. Writing it made the
  residual risks explicit: HS256 shared secret, no token revocation before expiry, the shared
  dashboard login limit, unsigned pickle model files, the schema owner able to drop the audit
  trigger, and LLM09 (reasoning that passes fact checks).
- `docs/DPIA.md` on the ICO template headings: legitimate interests (Art. 6(1)(f), Recital 49),
  minimisation, no Art. 22 decision, seven risks scored and mitigated with evidence, sign-off for
  research use only and the conditions for real logs.
- README: architecture diagram, Results-at-a-glance table generated from the reports, Day 14
  section, Limitations, Documentation index.

## Day 16 — Tue 1 Dec: the 4-page report

- `docs/report/report.tex` on the official ACL style files (`acl-org/acl-style-files`, final mode);
  `make report` builds `docs/report.pdf` (pdflatex + bibtex, build files in the git-ignored
  `docs/report/build/`). Four pages of content, then Limitations, Ethics Statement and references,
  which ACL does not count towards the limit.
- Sections follow blueprint §16: introduction and contributions, related work (CIC-IDS2017 and its
  errors, explainable IDS and LLM explanations, prompt injection), system, experimental setup,
  results, conclusion. One TikZ figure (the request flow, with the LLM marked as the only
  untrusted box) and three tables (detection, explanation ablations, injection).
- Every number is copied from `reports/*.json` or the README tables built from them; none is
  typed from memory. The abstract states the missed clarity target (3.67 against 4.0) and why.
- Found on the way: the README still said the validator has 10 checks. It has 11 since Day 12
  (the echo check). Fixed in the README diagram and the Day 9 note.
- 14 references, each checked against the publisher or arXiv page; page numbers are left out
  where I could not confirm them.
- Cutting to four pages meant choosing one message per section. The two findings worth the space:
  grounding does the work for techniques and the validator does the work for facts (the ablation
  table), and a worst-case model is a better test oracle for injection than the real model, which
  ignores most attacks on its own.

## Day 17 — Tue 1 Dec: application

- CV and cover letter for the Essex × Centerprise KTP (REQ10407) updated with the real numbers from
  `reports/results_summary.md` and a link to the report (kept outside this repo).
