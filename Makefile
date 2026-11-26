.PHONY: setup chunks index train artifacts serve ui test lint eval experiments docker-build package

setup:
	uv sync --all-groups
	pre-commit install

chunks:
	uv run python -m chatbot.offline.prepare

index:
	uv run python -m chatbot.offline.build index

train:
	uv run python -m chatbot.offline.build train

artifacts: chunks index train

serve:
	uv run uvicorn chatbot.api:app --host 0.0.0.0 --port 8000

ui:
	uv run streamlit run ui/app.py

test:
	uv run pytest --cov=chatbot --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

eval:
	uv run python -m evaluation.run ragas

experiments:
	uv run python -m evaluation.run experiments

docker-build:
	docker build --target api -t chatbot-api .
	docker build --target ui -t chatbot-ui .

package:
	git archive --format=zip --output=submission.zip HEAD
