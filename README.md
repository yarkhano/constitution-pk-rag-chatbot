# Constitution of Pakistan 1973 – Q&A Chatbot (RAG)

A chatbot that answers questions about the Constitution of Pakistan 1973.
It answers only from the text of the Constitution, shows the articles and
page numbers it used, and says so when the Constitution does not answer the question.

> For information only. This is not legal advice.

## How it works

![Question flow](docs/flow_online.png)

**Offline (runs once)**

1. Load the Constitution PDF (PyMuPDF Layout Loader).
2. Clean it: remove headers, page numbers, footnotes and amendment marks.
3. Group the text into 312 articles (1–280 plus lettered articles like 25A).
4. Split long articles into chunks of 400 tokens with 50 overlap → 408 chunks.
5. Embed the chunks with `BAAI/bge-small-en-v1.5` and store them in Pinecone. Build a BM25 index.
6. Train a scope classifier (TF-IDF + Logistic Regression) on 330 labelled questions.

![Offline steps](docs/flow_offline.png)

**Online (every question)**

1. Check the input (length, prompt injection, abuse) and mask CNIC, phone and email.
2. Rewrite short follow-up questions using the chat history.
3. Refuse questions that are not about the Constitution.
4. Search: exact article lookup + Pinecone + BM25, merged with Reciprocal Rank Fusion.
5. Re-rank the top 10 with a cross-encoder and keep the best 5.
6. The LLM writes the answer from those 5 chunks only, with citations
   (Groq `openai/gpt-oss-120b`, Gemini `gemini-2.5-flash` if Groq fails).
7. Check that every cited article was retrieved, add a disclaimer and show the sources.

## Tech stack

| Part | Tools |
|---|---|
| Language | Python 3.12, uv |
| Loading and chains | LangChain |
| Embeddings and re-ranking | sentence-transformers, bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2 |
| Search | Pinecone, rank_bm25 |
| Scope classifier | scikit-learn |
| LLMs | Groq, Google Gemini |
| API | FastAPI, Uvicorn, slowapi |
| UI | Streamlit |
| Evaluation | RAGAS, scikit-learn, matplotlib |
| Quality | pytest, ruff, mypy, pre-commit, pip-audit, gitleaks, GitHub Actions |

## Project structure

```
data/                  Constitution PDF, scope examples, test set
src/chatbot/
  core.py              settings, logging, request/response models
  api.py               FastAPI app (/chat, /chat/stream, /health, /ready)
  offline/prepare.py   load, clean, group into articles, chunk
  offline/build.py     embed + Pinecone + BM25, train scope classifier
  online/guards.py     input checks, PII masking, scope check, citation check
  online/retriever.py  exact lookup, dense, BM25, RRF, re-rank
  online/generator.py  prompt, LLM with fallback, streaming
  online/pipeline.py   joins all the steps together
ui/app.py              Streamlit chat page
evaluation/            retrieval metrics, RAGAS and experiments
tests/                 unit and API tests
notebooks/             practice notebook
config.yaml            all non-secret settings
```

## Setup

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and free API keys for
Pinecone, Groq and Google Gemini.

```bash
git clone https://github.com/yarkhano/constitution-pk-rag-chatbot.git
cd constitution-pk-rag-chatbot
cp .env.example .env        # then fill in your keys
make setup                  # install packages and git hooks
make artifacts              # build chunks, Pinecone index, BM25 and classifier
```

`.env` keys:

```
API_KEY=            any secret string; the UI sends it to the API
PINECONE_API_KEY=
GROQ_API_KEY=
GOOGLE_API_KEY=
API_URL=http://localhost:8000
```

Never commit `.env`. It is already in `.gitignore`.

## Run

Open two terminals:

```bash
make serve    # API on http://localhost:8000  (docs at /docs)
make ui       # chat page on http://localhost:8501
```

Example API call:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" -H "X-API-Key: <your API_KEY>" \
  -d '{"question": "What does Article 25 say?"}'
```

## Commands

| Command | What it does |
|---|---|
| `make setup` | Install all packages and pre-commit hooks |
| `make chunks` | Create `artifacts/chunks.jsonl` from the PDF |
| `make index` | Embed chunks, upload to Pinecone, build BM25 |
| `make train` | Train the scope classifier |
| `make artifacts` | Run chunks + index + train |
| `make serve` | Start the API |
| `make ui` | Start the Streamlit page |
| `make test` | Run tests with coverage (minimum 80%) |
| `make lint` | Run ruff and mypy |
| `uv run python -m evaluation.metrics` | Retrieval and scope classifier metrics |
| `make eval` | RAGAS answer quality |
| `make experiments` | Compare search methods and chunk sizes |

## Results

Test set: 119 questions (99 answerable, 20 not answerable). Results are saved in `results/`.

**Search methods (top 5, 99 questions)**

| Method | Recall@5 | MRR | Hit rate |
|---|---|---|---|
| BM25 only | 0.843 | 0.746 | 0.848 |
| Dense only | 0.980 | 0.927 | 0.980 |
| Hybrid (RRF) | 0.970 | 0.866 | 0.970 |
| **Hybrid + re-rank (used)** | **0.990** | **0.972** | **0.990** |

**Chunk sizes (hybrid + re-rank)**

| Size | Precision@5 | Recall@5 | MRR |
|---|---|---|---|
| 300 | 0.277 | 1.000 | 0.976 |
| **400 (used)** | **0.238** | **0.990** | **0.972** |
| 500 | 0.234 | 0.990 | 0.972 |
| 800 | 0.208 | 0.980 | 0.962 |

**Answer quality (RAGAS, 30 questions)**

| Metric | Score |
|---|---|
| Faithfulness | 0.929 |
| Context precision | 0.990 |
| Context recall | 1.000 |
| Refusal on unanswerable questions | 0.95 (19/20) |

**Scope classifier (held-out 20%)**: accuracy 0.86, precision 0.85, recall 0.88, F1 0.87.

**Speed**: about 4 seconds per answer on a laptop.

## Limitations

- English only.
- Only the Constitution; no other laws or court cases.
- Depends on free API limits (Pinecone, Groq, Gemini).
- The scope classifier sometimes rejects plain-language questions.

## Team

- Muhammad Yar Khan
- Zain Ul Hadi

## License

See [LICENSE](LICENSE).