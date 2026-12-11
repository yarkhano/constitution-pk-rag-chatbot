"""Shared fakes: fake Pinecone and fake LLM, so tests are fast and need no keys."""

import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

CHUNKS = [
    {
        "chunk_id": "art-19A-0",
        "article": "19A",
        "title": "Right to information",
        "page": 24,
        "text": "Article 19A. Right to information\nEvery citizen shall have the "
        "right to have access to information in all matters of public importance.",
    },
    {
        "chunk_id": "art-25-0",
        "article": "25",
        "title": "Equality of citizens",
        "page": 26,
        "text": "Article 25. Equality of citizens\n(1) All citizens are equal "
        "before law and are entitled to equal protection of law.",
    },
    {
        "chunk_id": "art-25A-0",
        "article": "25A",
        "title": "Right to education",
        "page": 26,
        "text": "Article 25A. Right to education\nThe State shall provide free "
        "and compulsory education to all children of the age of five to sixteen years.",
    },
]


class FakeEmbedder:
    """Stands in for SentenceTransformer: a fixed vector for any text."""

    def encode(self, text, normalize_embeddings=True):
        return np.ones(384) / np.sqrt(384)


class FakePineconeIndex:
    """Stands in for a Pinecone index: always returns the given ids in order."""

    def __init__(self, ids):
        self.ids = ids
        self.last_query = None

    def query(self, vector, top_k, namespace, include_metadata):
        self.last_query = {"top_k": top_k, "namespace": namespace}
        return {"matches": [{"id": i, "score": 0.9} for i in self.ids[:top_k]]}


class FakeBM25:
    """Stands in for BM25Okapi: score = number of question words found in the chunk."""

    def __init__(self, texts):
        self.docs = [set(t.lower().split()) for t in texts]

    def get_scores(self, words):
        return [sum(w in doc for w in words) for doc in self.docs]


class FakeReranker:
    """Stands in for CrossEncoder: score = number of shared words."""

    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


class FakeClassifier:
    """Stands in for the scope classifier: in scope if the question mentions law words."""

    def predict_proba(self, questions):
        words = ("article", "constitution", "right", "parliament", "court")
        p = 0.9 if any(w in questions[0].lower() for w in words) else 0.1
        return [[1 - p, p]]


@pytest.fixture
def chunks():
    return [dict(c) for c in CHUNKS]


@pytest.fixture
def fake_llm():
    return FakeListChatModel(responses=["All citizens are equal before law (Article 25)."])
