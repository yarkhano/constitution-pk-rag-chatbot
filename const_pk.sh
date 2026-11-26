#!/usr/bin/env bash
# const_pk.sh
# Creates the full project structure for constitution-pk-rag-chatbot
# inside the CURRENT folder (your cloned, empty repo).
#
# Usage (from inside the cloned repo, in Git Bash / bash):
#   bash const_pk.sh              # create everything
#   bash const_pk.sh --with-pdf   # also download the Constitution PDF into data/
#
# Safe to run twice: existing files are never overwritten.
set -euo pipefail

if [ ! -d .git ]; then
  echo "ERROR: run this inside your cloned repo (no .git folder found here)." >&2
  exit 1
fi

# ---------- helpers ----------
# put FILE : write stdin to FILE, creating folders; skip if FILE already exists
put() {
  local f="$1"
  if [ -e "$f" ]; then
    echo "skip    $f (already exists)"
    cat > /dev/null
  else
    mkdir -p "$(dirname "$f")"
    cat > "$f"
    echo "created $f"
  fi
}
# py FILE "purpose" : python file with a one-line docstring
py() { printf '"""%s"""\n' "$2" | put "$1"; }

echo "== Creating project structure in: $(pwd)"

# ---------- root: documentation and licence ----------
put README.md <<'EOF'
# constitution-pk-rag-chatbot

A chatbot that answers questions about the 1973 Constitution of Pakistan using only
the Constitution's text, and shows the exact article behind every answer.
It provides information only, not legal advice.

## Architecture
(Paste the architecture diagram here.)

## Quick start
```bash
cp .env.example .env        # then fill in your keys
make setup                  # install packages and git hooks
make artifacts              # parse, chunk, index, train (run once, before the app)
make serve                  # API on http://localhost:8000
make ui                     # Streamlit UI on http://localhost:8501
```

## Commands
See the Makefile. `make test`, `make lint`, `make eval` (testing phase only).

## Team
- Member 1: [name]
- Member 2: [name]
EOF

put LICENSE <<'EOF'
MIT License

Copyright (c) 2026 [Your Names]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

# ---------- root: packaging and settings ----------
# NOTE: uv.lock is NOT created here. Run `uv lock` after pyproject.toml is final.
put pyproject.toml <<'EOF'
[project]
name = "constitution-pk-rag-chatbot"
version = "0.1.0"
description = "RAG chatbot for the Constitution of Pakistan 1973"
requires-python = ">=3.11"
# Runtime packages only. Adjust names/versions as you build; then run: uv lock
dependencies = [
  "fastapi",
  "uvicorn[standard]",
  "pydantic-settings",
  "pyyaml",
  "pinecone",
  "langchain-core",
  "langchain-groq",
  "langchain-google-genai",
  "sentence-transformers",
  "rank-bm25",
  "scikit-learn",
  "joblib",
  "slowapi",
  "tenacity",
  "cachetools",
]

[dependency-groups]
offline = ["pdfplumber"]                         # only for make artifacts
eval = ["ragas", "pandas", "matplotlib"]         # testing phase only
ui = ["streamlit", "requests"]                   # UI image / local UI
dev = ["pytest", "pytest-cov", "httpx", "ruff", "mypy", "pre-commit", "pip-audit"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/chatbot"]

[tool.pytest.ini_options]
pythonpath = ["src", "."]
testpaths = ["tests"]
addopts = "-q"

[tool.ruff]
line-length = 100
src = ["src"]

[tool.ruff.lint]
select = ["E", "F", "I", "B", "T20"]             # T20 flags leftover print() calls

[tool.mypy]
python_version = "3.11"
mypy_path = "src"
namespace_packages = true
explicit_package_bases = true
ignore_missing_imports = true
EOF

# Makefile needs real TAB characters, so it is written with printf.
{
  printf '.PHONY: setup chunks index train artifacts serve ui test lint eval experiments docker-build package\n\n'
  printf 'setup:\n\tuv sync --all-groups\n\tpre-commit install\n\n'
  printf 'chunks:\n\tuv run python -m chatbot.offline.prepare\n\n'
  printf 'index:\n\tuv run python -m chatbot.offline.build index\n\n'
  printf 'train:\n\tuv run python -m chatbot.offline.build train\n\n'
  printf 'artifacts: chunks index train\n\n'
  printf 'serve:\n\tuv run uvicorn chatbot.api:app --host 0.0.0.0 --port 8000\n\n'
  printf 'ui:\n\tuv run streamlit run ui/app.py\n\n'
  printf 'test:\n\tuv run pytest --cov=chatbot --cov-report=term-missing\n\n'
  printf 'lint:\n\tuv run ruff check .\n\tuv run ruff format --check .\n\tuv run mypy src\n\n'
  printf 'eval:\n\tuv run python -m evaluation.run ragas\n\n'
  printf 'experiments:\n\tuv run python -m evaluation.run experiments\n\n'
  printf 'docker-build:\n\tdocker build --target api -t chatbot-api .\n\tdocker build --target ui -t chatbot-ui .\n\n'
  printf 'package:\n\tgit archive --format=zip --output=submission.zip HEAD\n'
} | put Makefile

put config.yaml <<'EOF'
# Non-secret settings. Secrets live in .env (never here).
embedding:
  model: BAAI/bge-small-en-v1.5
  dim: 384
chunking:
  max_tokens: 400
  overlap_tokens: 50
retrieval:
  dense_k: 20
  bm25_k: 20
  rrf_k: 60
  rerank_top_n: 5
  rerank_model: cross-encoder/ms-marco-MiniLM-L-6-v2
scope:
  threshold: 0.5
llm:
  primary:
    provider: groq
    model: SET_FROM_GROQ_CONSOLE
  fallback:
    provider: gemini
    model: SET_FROM_AI_STUDIO
  temperature: 0
  max_tokens: 600
  timeout_s: 20
pinecone:
  index: constitution-1973
  namespace: c400-o50
api:
  rate_limit: "30/minute"
  max_question_chars: 500
  history_turns: 4
EOF

put .env.example <<'EOF'
ENV=dev
API_KEY=
PINECONE_API_KEY=
GROQ_API_KEY=
GOOGLE_API_KEY=
API_URL=http://localhost:8000
EOF

# ---------- root: git and quality tooling ----------
put .gitignore <<'EOF'
.env
artifacts/
__pycache__/
*.pyc
.venv/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/
submission.zip
.DS_Store
EOF

put .pre-commit-config.yaml <<'EOF'
# Run `pre-commit autoupdate` once to bump these versions to the latest.
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.9
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/gitleaks/gitleaks
    rev: v8.18.4
    hooks:
      - id: gitleaks
EOF

# ---------- root: Docker ----------
put .dockerignore <<'EOF'
.git
.github
.env
.venv
__pycache__
tests
evaluation
data
docs
results
src/chatbot/offline
Makefile
docker-compose.yml
.pre-commit-config.yaml
*.md
# artifacts/ is NOT listed on purpose: it must be copied into the image
EOF

put Dockerfile <<'EOF'
# ---------- shared base for the API ----------
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
# runtime group only: no ragas, pytest or pdfplumber
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY config.yaml ./

# ---------- API image ----------
FROM base AS api
# bake the models into the image so containers start without downloading
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
COPY artifacts ./artifacts
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "chatbot.api:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------- UI image (tiny, separate) ----------
FROM python:3.12-slim AS ui
WORKDIR /app
RUN pip install --no-cache-dir streamlit requests
COPY ui ./ui
RUN useradd -m app
USER app
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
EOF

put docker-compose.yml <<'EOF'
# Local demo: starts the API and the UI together.
services:
  api:
    build:
      context: .
      target: api
    env_file: .env
    ports:
      - "8000:8000"
  ui:
    build:
      context: .
      target: ui
    environment:
      - API_URL=http://api:8000
      - API_KEY=${API_KEY}
    ports:
      - "8501:8501"
    depends_on:
      api:
        condition: service_healthy
EOF

# ---------- CI/CD ----------
put .github/workflows/ci-cd.yml <<'EOF'
name: ci-cd

on:
  push:
    branches: [main]
    tags: ["v*"]
  pull_request:

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: gitleaks/gitleaks-action@v2
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
      - uses: astral-sh/setup-uv@v5
      - name: Install everything
        run: uv sync --all-groups --frozen
      - name: Lint and format check
        run: |
          uv run ruff check .
          uv run ruff format --check .
      - name: Type check
        run: uv run mypy src
      - name: Tests with coverage
        run: uv run pytest --cov=chatbot --cov-fail-under=80
      - name: Security audit of dependencies
        run: uv run pip-audit
      - name: Docker build check (no push)
        run: |
          mkdir -p artifacts
          docker build --target api -t chatbot-api .
          docker build --target ui -t chatbot-ui .

  release:
    needs: test
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    env:
      PINECONE_API_KEY: ${{ secrets.PINECONE_API_KEY }}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      # All groups here is simple and safe; the Docker image itself installs runtime packages only.
      - name: Install packages
        run: uv sync --all-groups --frozen
      - name: Build artifacts (parse, chunk, index, train)
        run: make artifacts
      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      # NOTE: image names must be lowercase. If your GitHub username has capitals,
      # write the lowercase name by hand instead of ${{ github.repository }}.
      - uses: docker/build-push-action@v6
        with:
          context: .
          target: api
          push: true
          tags: ghcr.io/${{ github.repository }}-api:${{ github.ref_name }}
      - uses: docker/build-push-action@v6
        with:
          context: .
          target: ui
          push: true
          tags: ghcr.io/${{ github.repository }}-ui:${{ github.ref_name }}
      # TODO deploy: call your host's deploy hook, for example:
      # - run: curl -X POST "${{ secrets.DEPLOY_HOOK_URL }}"
EOF

# ---------- data ----------
mkdir -p data
echo 'id,question,ground_truth_answer,gold_articles,answerable,category,difficulty' | put data/test_set.csv
echo 'question,label' | put data/scope_examples.csv

if [ "${1:-}" = "--with-pdf" ] && [ ! -e data/constitution_1973.pdf ]; then
  echo "downloading the Constitution PDF..."
  curl -fL -o data/constitution_1973.pdf \
    "https://www.na.gov.pk/uploads/documents/1508233652_713.pdf" \
    || echo "WARNING: download failed. Put the PDF at data/constitution_1973.pdf by hand."
fi

# ---------- artifacts (generated later, gitignored) ----------
mkdir -p artifacts

# ---------- source code ----------
: | put src/chatbot/__init__.py
py src/chatbot/core.py "Settings (.env + config.yaml), JSON logging and shared data models."
py src/chatbot/api.py "FastAPI app: loads everything once at startup; /chat, /chat/stream, /health, /ready."
py src/chatbot/offline/prepare.py "OFFLINE: PDF -> clean text -> article chunks (writes artifacts/chunks.jsonl)."
py src/chatbot/offline/build.py "OFFLINE: 'index' (embed, Pinecone upsert, BM25, manifest) and 'train' (scope classifier)."
py src/chatbot/online/guards.py "ONLINE: input checks, PII masking, scope decision and output checks."
py src/chatbot/online/retriever.py "ONLINE: exact article lookup + hybrid search (Pinecone + BM25, RRF) + rerank."
py src/chatbot/online/generator.py "ONLINE: grounded prompt, LLM call, fallback model, streaming."
py src/chatbot/online/pipeline.py "ONLINE: loads artifacts and models once, then runs the steps in order."
py ui/app.py "Streamlit chat page. Talks to the API only (never to Pinecone or the LLM)."

# ---------- evaluation (testing phase only; not shipped to the cloud) ----------
py evaluation/metrics.py "Retrieval metrics (Precision@k, Recall@k, F1@k, MRR) and scope classifier metrics."
py evaluation/run.py "RAGAS scores and the search / chunk-size experiments. Testing phase only."
mkdir -p results
: | put results/.gitkeep

# ---------- tests ----------
py tests/conftest.py "Shared fakes: fake Pinecone and fake LLM, so tests are fast and need no keys."
py tests/test_offline.py "Tests for parsing and chunking."
py tests/test_online.py "Tests for guardrails, retrieval and scope decision."
py tests/test_api.py "API tests with FastAPI TestClient."

# ---------- docs ----------
put docs/survey.md <<'EOF'
# User Survey Questionnaire

Rate each statement from 1 (strongly disagree) to 5 (strongly agree).

1. The answers were correct.
2. The answers were easy to understand.
3. The article citations helped me trust the answer.
4. The chatbot answered quickly.
5. The chatbot refused questions it could not answer, instead of guessing.
6. I would use this chatbot again.

Open questions:
- What did you like most?
- What should be improved?
EOF

echo
echo "== Done. Files in the project:"
find . -path ./.git -prune -o -type f -print | sort
echo
echo "== Next steps"
echo "1. Put the Constitution PDF at data/constitution_1973.pdf  (or rerun: bash const_pk.sh --with-pdf)"
echo "2. Run: uv lock         (creates uv.lock after you finalise pyproject.toml)"
echo "3. Run: cp .env.example .env   and fill in your keys (never commit .env)"
echo "4. Commit:  git add . && git commit -m 'chore: scaffold project structure' && git push"
