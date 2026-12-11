"""ONLINE: loads artifacts and models once, then runs the steps in order."""

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from chatbot.core import ChatResponse, Settings, Source, Turn
from chatbot.online.generator import build_chain, build_llm, generate, stream
from chatbot.online.guards import (
    DISCLAIMER,
    FALLBACK_ANSWER,
    OUT_OF_SCOPE_ANSWER,
    check_input,
    check_output,
    cited_articles,
    is_in_scope,
)
from chatbot.online.retriever import Retriever

log = logging.getLogger(__name__)

ARTIFACTS = Path("artifacts")
MIN_RERANK_SCORE = -2.0  # below this, the best chunk is too weak: answer "not found" (tune in eval)
FOLLOW_UP_WORDS = {"it", "its", "that", "this", "they", "them", "these", "those", "he", "she"}

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "Rewrite the last question as one stand-alone question, using the conversation "
            "for context. Reply with the question only.\n\n"
            "Conversation:\n{history}\n\nLast question: {question}",
        )
    ]
)


def read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_manifest(manifest: dict, settings: Settings) -> None:
    """Refuse to start if the index was built with other settings than config.yaml."""
    expected = {
        "embedding_model": settings.embedding.model,
        "dim": settings.embedding.dim,
        "namespace": settings.pinecone.namespace,
        "max_tokens": settings.chunking.max_tokens,
        "overlap_tokens": settings.chunking.overlap_tokens,
    }
    wrong = {k: (manifest.get(k), v) for k, v in expected.items() if manifest.get(k) != v}
    if wrong:
        raise RuntimeError(f"artifacts do not match config.yaml, rebuild them: {wrong}")


def needs_rewrite(question: str, history: list[Turn]) -> bool:
    """Only short questions or ones with 'it', 'that', ... after earlier turns."""
    words = question.lower().replace("?", " ").split()
    return bool(history) and (len(words) <= 6 or bool(FOLLOW_UP_WORDS & set(words)))


def to_sources(chunks: list[dict]) -> list[Source]:
    return [
        Source(
            article=str(c.get("article") or c.get("title", "")),
            title=str(c.get("title", "")),
            page=c.get("page"),
            snippet=c["text"][:200],
        )
        for c in chunks
    ]


def cited_chunks(answer: str, chunks: list[dict], fallback: int = 2) -> list[dict]:
    """Only the chunks whose article the answer cites (one per article).

    If the answer cites nothing, keep the top `fallback` chunks.
    """
    cited = cited_articles(answer)
    picked: list[dict] = []
    seen: set[str] = set()
    for chunk in chunks:
        article = str(chunk.get("article", "")).upper()
        if article in cited and article not in seen:
            picked.append(chunk)
            seen.add(article)
    return picked or chunks[:fallback]


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        retriever: Any,
        classifier: Any,
        chain: Any,
        rewriter: Any = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.classifier = classifier
        self.chain = chain
        self.rewriter = rewriter

    @classmethod
    def load(cls, settings: Settings, artifacts: Path = ARTIFACTS) -> "Pipeline":
        """All one-time work: check manifest, load files and models, create clients, warm up."""
        from pinecone import Pinecone
        from sentence_transformers import CrossEncoder, SentenceTransformer

        manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
        check_manifest(manifest, settings)
        chunks = read_chunks(artifacts / "chunks.jsonl")
        bm25 = joblib.load(artifacts / "bm25.pkl")
        classifier = joblib.load(artifacts / "scope_clf.joblib")

        r = settings.retrieval
        retriever = Retriever(
            chunks=chunks,
            bm25=bm25["bm25"],
            bm25_ids=bm25["ids"],
            embedder=SentenceTransformer(settings.embedding.model),
            pinecone_index=Pinecone(api_key=settings.pinecone_api_key).Index(
                settings.pinecone.index
            ),
            namespace=settings.pinecone.namespace,
            reranker=CrossEncoder(r.rerank_model, max_length=256),
            dense_k=r.dense_k,
            bm25_k=r.bm25_k,
            rrf_k=r.rrf_k,
            top_n=r.rerank_top_n,
        )
        llm = build_llm(settings)
        rewriter = REWRITE_PROMPT | llm | StrOutputParser()
        pipeline = cls(settings, retriever, classifier, build_chain(llm), rewriter)
        pipeline.warm_up()
        return pipeline

    def warm_up(self) -> None:
        """One search at startup, so the first user does not wait for lazy loading."""
        try:
            self.retriever.search("What does Article 25 say?")
        except Exception:
            log.warning("warm-up query failed", exc_info=True)

    def ready(self) -> bool:
        """True if Pinecone answers."""
        try:
            self.retriever.index.describe_index_stats()
            return True
        except Exception:
            return False

    def _prepare(
        self, question: str, history: list[Turn], timings: dict[str, float]
    ) -> tuple[str, list[dict], str | None]:
        """Steps before the LLM. Returns (question, chunks, early answer or None)."""
        start = time.perf_counter()
        question = check_input(question, self.settings.api.max_question_chars)
        timings["input"] = _ms(start)

        if self.rewriter is not None and needs_rewrite(question, history):
            start = time.perf_counter()
            text = "\n".join(f"{t.role}: {t.content}" for t in history)
            question = self.rewriter.invoke({"history": text, "question": question}).strip()
            timings["rewrite"] = _ms(start)

        start = time.perf_counter()
        in_scope = is_in_scope(question, self.classifier, self.settings.scope.threshold)
        timings["scope"] = _ms(start)
        if not in_scope:
            return question, [], OUT_OF_SCOPE_ANSWER

        start = time.perf_counter()
        chunks = self.retriever.search(question)
        timings["retrieve"] = _ms(start)
        exact = bool(self.retriever.exact_lookup(question))
        if not chunks or (not exact and chunks[0].get("score", 0.0) < MIN_RERANK_SCORE):
            return question, [], FALLBACK_ANSWER
        return question, chunks, None

    def answer(self, question: str, history: list[Turn] | None = None) -> ChatResponse:
        """Run all steps in order and time each one."""
        timings: dict[str, float] = {}
        total = time.perf_counter()
        question, chunks, early = self._prepare(question, history or [], timings)
        if early is not None:
            timings["total"] = _ms(total)
            in_scope = early != OUT_OF_SCOPE_ANSWER
            return ChatResponse(
                answer=f"{early}\n\n{DISCLAIMER}", sources=[], in_scope=in_scope, latency_ms=timings
            )

        start = time.perf_counter()
        text = generate(self.chain, question, chunks)
        timings["generate"] = _ms(start)

        start = time.perf_counter()
        text = check_output(text, chunks)
        timings["output"] = _ms(start)
        timings["total"] = _ms(total)
        return ChatResponse(
            answer=text,
            sources=to_sources(cited_chunks(text, chunks)),
            in_scope=True,
            latency_ms=timings,
        )

    def stream_answer(
        self, question: str, history: list[Turn] | None = None
    ) -> tuple[list[Source], Iterator[str]]:
        """Sources first, then the answer piece by piece (ends with the disclaimer)."""
        timings: dict[str, float] = {}
        question, chunks, early = self._prepare(question, history or [], timings)
        if early is not None:
            return [], iter([early, f"\n\n{DISCLAIMER}"])

        def pieces() -> Iterator[str]:
            yield from stream(self.chain, question, chunks)
            yield f"\n\n{DISCLAIMER}"

        return to_sources(chunks), pieces()


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
