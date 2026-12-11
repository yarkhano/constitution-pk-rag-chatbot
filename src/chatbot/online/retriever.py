"""ONLINE: exact article lookup + hybrid search (Pinecone + BM25, RRF) + rerank."""

import re
from typing import Any

# bge models expect this prefix on queries (not on documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ARTICLE_QUERY_RE = re.compile(r"\barticle\s+(\d{1,3}[a-z]{0,3})\b", re.IGNORECASE)


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: merge ranked id lists without comparing their scores."""
    scores: dict[str, float] = {}
    for ranks in rank_lists:  # one list per search method
        for pos, chunk_id in enumerate(ranks):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + pos + 1)
    return sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)


def build_article_map(chunks: list[dict]) -> dict[str, list[dict]]:
    """'25' -> all chunks of Article 25, in order."""
    article_map: dict[str, list[dict]] = {}
    for chunk in chunks:
        if chunk.get("article"):
            article_map.setdefault(str(chunk["article"]).upper(), []).append(chunk)
    return article_map


class Retriever:
    def __init__(
        self,
        chunks: list[dict],
        bm25: Any,
        bm25_ids: list[str],
        embedder: Any,
        pinecone_index: Any,
        namespace: str,
        reranker: Any,
        dense_k: int = 20,
        bm25_k: int = 20,
        rrf_k: int = 60,
        top_n: int = 5,
    ) -> None:
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.article_map = build_article_map(chunks)
        self.bm25 = bm25
        self.bm25_ids = bm25_ids
        self.embedder = embedder
        self.index = pinecone_index
        self.namespace = namespace
        self.reranker = reranker
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.rrf_k = rrf_k
        self.top_n = top_n

    def exact_lookup(self, question: str) -> list[dict]:
        """Chunks of every article named in the question ('Article 25', 'article 19a')."""
        found: list[dict] = []
        for number in ARTICLE_QUERY_RE.findall(question):
            found.extend(self.article_map.get(number.upper(), []))
        return found

    def dense_search(self, question: str) -> list[str]:
        vector = self.embedder.encode(QUERY_PREFIX + question, normalize_embeddings=True)
        result = self.index.query(
            vector=vector.tolist(),
            top_k=self.dense_k,
            namespace=self.namespace,
            include_metadata=False,
        )
        return [match["id"] for match in result["matches"]]

    def keyword_search(self, question: str) -> list[str]:
        scores = self.bm25.get_scores(question.lower().split())
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.bm25_ids[i] for i in best[: self.bm25_k]]

    def rerank(self, question: str, chunks: list[dict]) -> list[dict]:
        """Score each (question, chunk) pair with the cross-encoder and keep the best."""
        if not chunks:
            return []
        scores = self.reranker.predict([(question, c["text"]) for c in chunks])
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [{**chunk, "score": float(score)} for chunk, score in ranked[: self.top_n]]

    def search(self, question: str) -> list[dict]:
        """Exact matches first, then the reranked hybrid results (no duplicates)."""
        exact = self.exact_lookup(question)
        fused = rrf([self.dense_search(question), self.keyword_search(question)], self.rrf_k)
        # rerank only the best 10 candidates (the reranker is the slowest step)
        candidates = [self.by_id[i] for i in fused if i in self.by_id][:10]
        reranked = self.rerank(question, candidates)
        exact_ids = {c["chunk_id"] for c in exact}
        return exact + [c for c in reranked if c["chunk_id"] not in exact_ids]
