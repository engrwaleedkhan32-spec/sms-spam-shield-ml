.PHONY: install lint fix test cov latency train demo-model app docker gates clean
PY ?= python

install:
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e . --no-deps

lint:
	ruff check . && ruff format --check .

fix:
	ruff check --fix . && ruff format .

test:
	pytest -m "not latency"

cov:
	pytest -m "not latency" --cov=spamshield --cov-report=term-missing --cov-fail-under=70

latency:
	SPAMSHIELD_REQUIRE_ARTEFACT=1 pytest -m latency --benchmark-json=reports/benchmark.json

train:
	$(PY) -m spamshield.train --download

demo-model:  # offline demo on SYNTHETIC data; never commit or deploy this
	$(PY) -m spamshield.train --synthetic --n-boot 200

gates:
	$(PY) scripts/check_gates.py

app:
	streamlit run app/streamlit_app.py

docker:
	docker build -t sms-spam-shield:local . && docker run --rm -p 8501:8501 sms-spam-shield:local

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov logs/*.jsonl
