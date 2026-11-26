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
