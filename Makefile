# LabelLoop - common commands. `make help` lists them.
PY ?= python
ZS_MODELS ?= yoloe-26l-seg.pt
SAM ?= sam2.1_b.pt
BEST ?= learner_uncertainty_s0_n400
SEEDS ?= 0

.PHONY: help up up-gpu down test dev eval data zero-shot curve simulate failures figures

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-12s %s\n", $$1, $$2}'

up: ## run the app (CPU-safe) at http://localhost:8000
	docker compose up --build

up-gpu: ## run the app with the NVIDIA GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

down: ## stop the app
	docker compose down

test: ## backend tests (no GPU, no downloads)
	cd backend && $(PY) -m pytest -q

dev: ## API with embedded worker on :8000 + Vite on :5173
	cd backend && LL_EMBEDDED_WORKER=1 uvicorn app.main:app --reload --port 8000 & cd frontend && npm run dev

data: ## download TACO and build the 6-class splits
	$(PY) eval/prepare_taco.py --download

zero-shot: ## zero-shot quality on the test split
	$(PY) eval/run_models.py zero-shot --models $(ZS_MODELS)

curve: ## learning curves, random vs uncertainty selection
	$(PY) eval/run_models.py curve --seeds $(SEEDS)

simulate: ## simulated annotator: actions per object, manual vs assisted
	$(PY) eval/simulate_annotator.py --segmenter $(SAM) --sources $(basename $(notdir $(wildcard eval/results/preds/zeroshot_*.json))) learner_uncertainty_s0_n25 learner_uncertainty_s0_n100 $(BEST)

failures: ## failure-case gallery for the best model
	$(PY) eval/failure_cases.py $(BEST)

figures: ## figures + eval/results/RESULTS.md
	$(PY) eval/make_figures.py

eval: zero-shot curve simulate failures figures ## everything that needs no humans (GPU, ~2-3 h)
