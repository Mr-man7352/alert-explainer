.PHONY: evaluate ablation ablation-table human-form human-ratings results-summary injection injection-live injection-replay security ui seed-demo setup lint format test test-postgres db-up db-down migrate api up privacy-check load-alerts audit-verify retention etl split train-lgbm bench-mlp train-mlp cross-day compare pipeline demo inventory build-alerts severity-table attack-kb retrieval-check alerts explain explain-template eval-explanations report

setup:            ## install deps and git hooks
	uv sync
	@uv run python -c "import lightgbm" 2>/dev/null || { \
	  echo "LightGBM cannot load OpenMP (libomp). On macOS run: scripts/fix_libomp_macos.sh"; \
	  echo "(or install native Homebrew and: brew install libomp). See README > Troubleshooting."; \
	  exit 1; }
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

db-up:
	docker compose up -d db

migrate:          ## Day 11: create/upgrade the schema (MIGRATION_DATABASE_URL, else DATABASE_URL)
	uv run ae init-db

api:              ## Day 11: run the API on http://127.0.0.1:8000 (docs at /docs)
	uv run ae api

up:               ## Day 11: db + migrations + api in Docker
	docker compose up -d --build

test-postgres:    ## Day 11: PostgreSQL-only checks, as the app role (after `make db-up migrate`)
	AE_TEST_POSTGRES_URL="$$(grep '^DATABASE_URL=' .env | cut -d= -f2-)" uv run pytest tests/api/test_migrations.py -k postgres -rs

privacy-check:    ## Day 10: no identifier reaches the LLM → reports/privacy_check.{json,md}
	uv run ae privacy-check --model lgbm

load-alerts:      ## Day 11: import data/alerts/alerts_lgbm.json into the database (pseudonymised)
	uv run ae load-alerts --model lgbm

audit-verify:     ## Day 11: check the audit log's hash chain
	uv run ae audit-verify

retention:        ## Day 11: delete alerts older than AE_RETENTION_DAYS, shred unused vault entries
	uv run ae retention

db-down:
	docker compose down

etl:              ## Day 2: data/raw/**/*.csv -> data/processed/flows.parquet + docs/data_card.md
	uv run ae etl

split:            ## Day 3: stratified 70/15/15 + cross-day split
	uv run ae split

train-lgbm:       ## Day 3: LightGBM baseline -> models/lgbm + reports/lgbm_metrics.json
	uv run ae train-lgbm

pipeline: etl split train-lgbm train-mlp cross-day compare

demo:             ## whole pipeline on small synthetic data in data/demo (no download needed)
	uv run ae demo

bench-mlp:
	uv run ae bench-mlp

train-mlp:
	uv run ae train-mlp

cross-day:
	uv run ae cross-day

compare:
	uv run ae compare

inventory:        ## Day 6: synthetic asset inventory -> data/inventory.csv
	uv run ae inventory

build-alerts:     ## Day 6: 100 alerts from each model -> data/alerts/, reports/alerts_summary_*.json
	uv run ae build-alerts --model lgbm
	uv run ae build-alerts --model mlp

severity-table:   ## Day 6: docs/severity_rules.md
	uv run ae severity-table

attack-kb:        ## Day 7: pinned ATT&CK STIX download + parse -> data/attack/kb.json
	uv run ae attack-kb

retrieval-check:  ## Day 7: reports/retrieval_check.md (downloads MiniLM once from Hugging Face)
	uv run ae retrieval-check

alerts: inventory build-alerts severity-table attack-kb retrieval-check

explain:          ## Day 8: 20 alerts explained by the local Ollama model (needs `ollama serve`)
	uv run ae explain --model lgbm --n 20

explain-template: ## Day 9: same alerts, template only (no LLM) - the fallback baseline
	uv run ae explain --model lgbm --n 20 --llm none --tag template

eval-explanations: ## Day 9: re-validate stored outputs -> reports/explanation_metrics_lgbm.*
	uv run ae eval-explanations --model lgbm

injection:        ## Day 12: worst-case (obedient) model, no LLM -> reports/injection_worst_case.*
	uv run ae injection --llm obedient

injection-live:   ## Day 12: the local model (~2 h, resumable) -> reports/injection_results.*
	uv run ae injection --llm ollama

injection-replay: ## Day 12: re-run from tests/injection/responses.jsonl (what CI does)
	uv run ae injection --llm replay

security:         ## Day 12: Bandit + pip-audit, as in CI
	uv run bandit -c pyproject.toml -r src -q
	uv export --locked --no-dev --no-emit-project --no-hashes --format requirements-txt -q \
	  | grep -v '^en-core-web-sm @' > .audit-requirements.txt
	uvx pip-audit==2.10.1 -r .audit-requirements.txt --no-deps --disable-pip --progress-spinner off

seed-demo:        ## Day 13: demo users (AE_DEMO_PASSWORD) + the LightGBM alerts
	uv run ae seed-demo

ui:               ## Day 13: the dashboard on http://localhost:8501 (needs `make api`)
	uv run streamlit run src/alert_explainer/ui/dashboard.py

EXTRA_MODELS ?=

evaluate:         ## Day 14: all 100 alerts, production pipeline + template baseline (~1-1.5 h, resumable)
	uv run ae evaluate --model lgbm

ablation:         ## Day 14: no-grounding calls (~1 h, resumable) + reports/ablation_lgbm.md
	uv run ae ablation --model lgbm $(if $(EXTRA_MODELS),--extra-models "$(EXTRA_MODELS)")

ablation-table:   ## Day 14: rebuild the ablation table from what has run (no model calls)
	uv run ae ablation --model lgbm --llm none $(if $(EXTRA_MODELS),--extra-models "$(EXTRA_MODELS)")

human-form:       ## Day 14: docs/human_rating/ (Google Apps Script that builds the rating forms)
	uv run ae human-form --model lgbm

human-ratings:    ## Day 14: make human-ratings MANAGER_CSV=... [ANALYST_CSV=...] -> reports/human_ratings.md
	uv run ae human-ratings $(if $(MANAGER_CSV),--manager-csv "$(MANAGER_CSV)") $(if $(ANALYST_CSV),--analyst-csv "$(ANALYST_CSV)")

results-summary:  ## Day 14: blueprint section 2 table -> reports/results_summary.md and README
	uv run ae results-summary --readme

report:           ## Day 16: docs/report/report.tex -> docs/report.pdf (needs pdflatex + bibtex, e.g. MacTeX)
	cd docs/report && mkdir -p build && \
	  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex >/dev/null && \
	  (cd build && BIBINPUTS=.. BSTINPUTS=.. bibtex report >/dev/null) && \
	  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex >/dev/null && \
	  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex >/dev/null && \
	  cp build/report.pdf ../report.pdf && echo "docs/report.pdf: $$(pdfinfo ../report.pdf 2>/dev/null | grep Pages || echo built)"
