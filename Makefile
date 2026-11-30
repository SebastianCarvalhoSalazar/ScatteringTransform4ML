PY ?= python
.PHONY: install dev lint test test-all train evaluate experiments app screenshots docker

install:            ## runtime dependencies + package
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install --no-deps -e .
dev:                ## + test/lint tooling
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install --no-deps -e .
lint:
	ruff check src tests apps
test:               ## fast unit tests (synthetic data)
	pytest -m "not slow"
test-all:           ## unit + integration tests (real data, shipped model, apps)
	pytest
train:              ## train the default model -> models/kyberge, reports/kyberge
	wst4ml train --config configs/kyberge.toml --n-jobs 4
evaluate:
	wst4ml evaluate --model models/kyberge
experiments:        ## full experiment suite -> reports/experiments (~15-25 min on 4 cores)
	wst4ml experiment --config configs/kyberge.toml --output reports/experiments --n-jobs 4
app:                ## multipage UI: clasificar · modelo y evaluación · entrenar
	streamlit run apps/app.py
screenshots:        ## regenerate docs/assets (needs the app running on :8501 and Playwright)
	python scripts/capture_screenshots.py --upload-dir docs/assets/samples
docker:
	docker build -t wst4ml-app . && docker run --rm -p 8501:8501 wst4ml-app
