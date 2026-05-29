.PHONY: install dev test lint format api ui demo docker-up docker-down clean

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests
	mypy src

format:
	ruff format src tests
	ruff check src tests --fix

api:
	uvicorn tracewhisperer.api.main:app --reload --host 0.0.0.0 --port 8000

ui:
	streamlit run src/tracewhisperer/ui/streamlit_app.py

demo:
	python scripts/load_demo_data.py --db .tracewhisperer/tracewhisperer.sqlite3

docker-up:
	docker compose up --build

docker-down:
	docker compose down -v

clean:
	rm -rf .tracewhisperer .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
