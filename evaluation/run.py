"""RAGAS scores and the search / chunk-size experiments. Testing phase only.

make eval         -> python -m evaluation.run ragas [--limit 30]
make experiments  -> python -m evaluation.run experiments

ragas:        Groq answers the test questions (cached in results/ragas_answers.csv, so a re-run
              does not ask again), then Gemini judges them with RAGAS: faithfulness, answer
              relevancy, context precision, context recall. Also checks that unanswerable
              questions are refused.
experiments:  retrieval metrics for BM25 vs dense vs hybrid vs hybrid + rerank, and for chunk
              sizes 300 / 400 / 500 / 800. Dense search for the chunk sizes is done in memory
              (exact cosine similarity), so nothing extra is written to Pinecone.
"""

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from evaluation.metrics import (
    RESULTS,
    articles_of,
    load_test_set,
    save_csv,
    score_retrieval,
)

log = logging.getLogger("evaluation.run")

ANSWERS_CACHE = RESULTS / "ragas_answers.csv"
CHUNK_SIZES = [300, 400, 500, 800]
PAUSE_S = 2.0  # between LLM calls, to stay under the free rate limits


# --------------------------------------------------------------------------- plots


def bar_chart(labels: list[str], series: dict[str, list[float]], title: str, path: Path) -> None:
    """Grouped bar chart: one group per label, one bar per series."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.6), 4))
    for i, (name, values) in enumerate(series.items()):
        positions = [x + i * width for x in range(len(labels))]
        bars = ax.bar(positions, values, width, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks([x + width * (len(series) - 1) / 2 for x in range(len(labels))], labels)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(series))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- RAGAS


class LocalEmbeddings:
    """LangChain-style embeddings on top of our own SentenceTransformer (for RAGAS)."""

    def __init__(self, encoder: Any, name: str) -> None:
        self.encoder = encoder
        self.model = name  # RAGAS reads this name for its usage logs

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encoder.encode(text, normalize_embeddings=True).tolist()

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


def read_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def collect_answers(pipeline: Any, rows: list[dict]) -> list[dict]:
    """Retrieve + answer each question with the real pipeline parts. Cached to CSV."""
    from chatbot.online.generator import generate

    cache = read_cache(ANSWERS_CACHE)
    for row in rows:
        if row["id"] in cache:
            continue
        chunks = pipeline.retriever.search(row["question"])
        answer = generate(pipeline.chain, row["question"], chunks)
        cache[row["id"]] = {
            "id": row["id"],
            "question": row["question"],
            "answer": answer,
            "contexts": json.dumps([c["text"] for c in chunks], ensure_ascii=False),
            "reference": row["ground_truth_answer"],
        }
        save_csv(list(cache.values()), ANSWERS_CACHE)  # save after each one: safe to stop
        log.info("answered %s/%s", len(cache), len(rows))
        time.sleep(PAUSE_S)
    return [cache[row["id"]] for row in rows]


def check_unanswerable(pipeline: Any, rows: list[dict]) -> list[dict]:
    """For questions the Constitution cannot answer, the bot should refuse, not invent."""
    from chatbot.online.guards import FALLBACK_ANSWER, OUT_OF_SCOPE_ANSWER

    refusal_markers = (
        FALLBACK_ANSWER[:40].lower(),
        OUT_OF_SCOPE_ANSWER[:40].lower(),
        "does not",
        "not answer",
        "not contain",
        "not mention",
        "no information",
    )
    out = []
    for row in rows:
        answer = pipeline.answer(row["question"]).answer
        refused = any(marker in answer.lower() for marker in refusal_markers)
        out.append(
            {
                "id": row["id"],
                "question": row["question"],
                "refused": int(refused),
                "answer": answer[:300],
            }
        )
        time.sleep(PAUSE_S)
    return out


def run_ragas(limit: int) -> None:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage data sent to the RAGAS team
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    from chatbot.core import get_settings
    from chatbot.online.pipeline import Pipeline

    settings = get_settings()
    pipeline = Pipeline.load(settings)

    answerable = load_test_set(answerable_only=True)[:limit]
    answers = collect_answers(pipeline, answerable)

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": a["question"],
                "retrieved_contexts": json.loads(a["contexts"]),
                "response": a["answer"],
                "reference": a["reference"],
            }
            for a in answers
        ]
    )
    judge = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=settings.llm.fallback.model,
            temperature=0,
            google_api_key=settings.google_api_key,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        LocalEmbeddings(pipeline.retriever.embedder, settings.embedding.model)
    )
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(strictness=1),  # Gemini allows only 1 answer per call
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=2, timeout=180, max_retries=3),
    )
    scores = result.to_pandas()
    scores.insert(0, "id", [a["id"] for a in answers])
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "ragas_scores.csv", index=False)

    metric_names = [c for c in scores.columns if scores[c].dtype.kind == "f"]
    summary = {name: round(float(scores[name].mean()), 3) for name in metric_names}

    unanswerable = [r for r in load_test_set() if r["answerable"] == "no"]
    refusals = check_unanswerable(pipeline, unanswerable)
    save_csv(refusals, RESULTS / "unanswerable_check.csv")
    summary["questions"] = len(answers)
    summary["unanswerable_refusal_rate"] = round(
        sum(r["refused"] for r in refusals) / len(refusals), 3
    )
    save_csv([summary], RESULTS / "ragas_summary.csv")
    bar_chart(
        ["RAGAS"],
        {name: [summary[name]] for name in metric_names},
        f"RAGAS scores ({len(answers)} questions, judge: Gemini)",
        RESULTS / "ragas_scores.png",
    )
    log.info("RAGAS: %s", summary)


# --------------------------------------------------------------------------- experiments


def compare_search_methods(pipeline: Any, rows: list[dict]) -> None:
    """BM25 vs dense vs hybrid (RRF) vs hybrid + rerank, on the live index."""
    from chatbot.online.retriever import rrf

    r = pipeline.retriever
    runs: dict[str, dict[str, list[str]]] = {
        "BM25": {},
        "Dense": {},
        "Hybrid (RRF)": {},
        "Hybrid + rerank": {},
    }
    for row in rows:  # one Pinecone call per question, reused by every method
        q = row["question"]
        dense, keyword = r.dense_search(q), r.keyword_search(q)
        fused = rrf([dense, keyword], r.rrf_k)
        candidates = [r.by_id[i] for i in fused if i in r.by_id][:10]
        runs["BM25"][q] = articles_of([r.by_id[i] for i in keyword])
        runs["Dense"][q] = articles_of([r.by_id[i] for i in dense if i in r.by_id])
        runs["Hybrid (RRF)"][q] = articles_of([r.by_id[i] for i in fused if i in r.by_id])
        runs["Hybrid + rerank"][q] = articles_of(r.rerank(q, candidates))

    table = []
    for method, results in runs.items():
        _, summary = score_retrieval(lambda q, res=results: res[q], rows)
        table.append({"method": method, **summary})
    save_csv(table, RESULTS / "experiments_methods.csv")
    plot_table(table, "method", "Search methods (k=5)", RESULTS / "experiments_methods.png")
    log.info("methods: %s", table)


class MemoryIndex:
    """Stands in for Pinecone during experiments: exact cosine search in memory."""

    def __init__(self, vectors: Any, ids: list[str]) -> None:
        self.vectors = vectors
        self.ids = ids

    def query(self, vector: list[float], top_k: int, **_: Any) -> dict:
        import numpy as np

        scores = self.vectors @ np.asarray(vector)
        best = np.argsort(-scores)[:top_k]
        return {"matches": [{"id": self.ids[i], "score": float(scores[i])} for i in best]}


def compare_chunk_sizes(pipeline: Any, rows: list[dict], settings: Any) -> None:
    """Rebuild chunks at each size and measure hybrid + rerank retrieval."""
    from rank_bm25 import BM25Okapi

    from chatbot.offline.prepare import (
        chunk_articles,
        clean_data,
        group_into_articles,
        load_sections,
    )
    from chatbot.online.retriever import Retriever, rrf

    articles = group_into_articles(clean_data(load_sections()))
    live = pipeline.retriever
    table = []
    for size in CHUNK_SIZES:
        docs = chunk_articles(articles, size, settings.chunking.overlap_tokens)
        chunks = [{"text": d.page_content, **d.metadata} for d in docs]
        ids = [c["chunk_id"] for c in chunks]
        vectors = live.embedder.encode(
            [c["text"] for c in chunks], batch_size=32, normalize_embeddings=True
        )
        r = Retriever(
            chunks=chunks,
            bm25=BM25Okapi([c["text"].lower().split() for c in chunks]),
            bm25_ids=ids,
            embedder=live.embedder,
            pinecone_index=MemoryIndex(vectors, ids),
            namespace="",
            reranker=live.reranker,
        )

        def search(q: str, r: Retriever = r) -> list[str]:
            fused = rrf([r.dense_search(q), r.keyword_search(q)], r.rrf_k)
            return articles_of(r.rerank(q, [r.by_id[i] for i in fused][:10]))

        _, summary = score_retrieval(search, rows)
        table.append({"chunk_size": size, "chunks": len(chunks), **summary})
        log.info("chunk size %s: %s", size, summary)
    save_csv(table, RESULTS / "experiments_chunk_sizes.csv")
    plot_table(
        table,
        "chunk_size",
        "Chunk size (hybrid + rerank, k=5)",
        RESULTS / "experiments_chunk_sizes.png",
    )


def plot_table(table: list[dict], label_key: str, title: str, path: Path) -> None:
    metrics = ["precision@5", "recall@5", "f1@5", "mrr"]
    bar_chart(
        [str(row[label_key]) for row in table],
        {m: [row[m] for row in table] for m in metrics},
        title,
        path,
    )


def run_experiments() -> None:
    from chatbot.core import get_settings
    from chatbot.online.pipeline import Pipeline

    settings = get_settings()
    pipeline = Pipeline.load(settings)
    rows = load_test_set(answerable_only=True)
    compare_search_methods(pipeline, rows)
    compare_chunk_sizes(pipeline, rows, settings)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("command", choices=["ragas", "experiments"])
    parser.add_argument("--limit", type=int, default=30, help="questions for RAGAS (rate limits)")
    args = parser.parse_args()
    if args.command == "ragas":
        run_ragas(args.limit)
    else:
        run_experiments()


if __name__ == "__main__":
    main()
