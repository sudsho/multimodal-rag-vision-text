.PHONY: install smoke test lint serve ui index evals docker clean

install:
	pip install -r requirements.txt

smoke:
	python scripts/smoke.py

test:
	pytest -q

lint:
	python -m ruff check src tests scripts evals

serve:
	python serve.py

ui:
	streamlit run streamlit_app.py

index:
	python scripts/build_index.py --src data/raw --out data/index

evals:
	python scripts/run_evals.py

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ */__pycache__
