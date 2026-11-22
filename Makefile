.PHONY: setup lint format test db-up db-down etl split train-lgbm bench-mlp train-mlp cross-day compare pipeline demo inventory build-alerts severity-table attack-kb retrieval-check alerts explain explain-template eval-explanations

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
