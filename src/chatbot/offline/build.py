"""OFFLINE: 'index' (embed, Pinecone upsert, BM25, manifest) and 'train' (scope classifier).

Run with `make index` (same as `python -m chatbot.offline.build index`).
"""

import hashlib
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import yaml

log = logging.getLogger(__name__)

PDF_PATH = Path("data/constitution_1973.pdf")
CHUNKS_PATH = Path("artifacts/chunks.jsonl")
BM25_PATH = Path("artifacts/bm25.pkl")
MANIFEST_PATH = Path("artifacts/manifest.json")
CONFIG_PATH = Path("config.yaml")
BATCH_SIZE = 100  # vectors per Pinecone upsert request


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    """Read artifacts/chunks.jsonl: one chunk dictionary per line."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def embed(chunks: list[dict], model_name: str) -> list[list[float]]:
    """One 384-number vector per chunk, in the same order as the chunks."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return vectors.tolist()


def upload_to_pinecone(chunks: list[dict], vectors: list[list[float]], config: dict) -> None:
    """Create the index once, then upsert all vectors into the namespace."""
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    name = config["pinecone"]["index"]
    namespace = config["pinecone"]["namespace"]

    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=config["embedding"]["dim"],
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(name)

    records = [
        {"id": chunk["chunk_id"], "values": vector, "metadata": chunk}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    for i in range(0, len(records), BATCH_SIZE):
        index.upsert(vectors=records[i : i + BATCH_SIZE], namespace=namespace)
    log.info("upserted %d vectors into %s / %s", len(records), name, namespace)


def build_bm25(chunks: list[dict], path: Path = BM25_PATH) -> None:
    """Keyword index over the chunk texts, saved with the matching chunk ids."""
    from rank_bm25 import BM25Okapi

    tokenized = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"bm25": bm25, "ids": [c["chunk_id"] for c in chunks]}, path)
    log.info("saved BM25 over %d chunks to %s", len(chunks), path)


def write_manifest(chunks: list[dict], config: dict, path: Path = MANIFEST_PATH) -> None:
    """Record how the index was built, so the app can check it uses the same settings."""
    manifest = {
        "embedding_model": config["embedding"]["model"],
        "dim": config["embedding"]["dim"],
        "pinecone_index": config["pinecone"]["index"],
        "namespace": config["pinecone"]["namespace"],
        "max_tokens": config["chunking"]["max_tokens"],
        "overlap_tokens": config["chunking"]["overlap_tokens"],
        "pdf_sha256": hashlib.sha256(PDF_PATH.read_bytes()).hexdigest(),
        "n_chunks": len(chunks),
        "built_at": datetime.now(UTC).isoformat(),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("wrote manifest to %s", path)


def index() -> None:
    from dotenv import load_dotenv

    load_dotenv()  # puts PINECONE_API_KEY from .env into the environment
    config = load_config()
    chunks = load_chunks()
    vectors = embed(chunks, config["embedding"]["model"])
    upload_to_pinecone(chunks, vectors, config)
    build_bm25(chunks)
    write_manifest(chunks, config)


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    command = argv[1] if len(argv) > 1 else ""
    if command == "index":
        index()
    else:
        raise SystemExit("usage: python -m chatbot.offline.build index")


if __name__ == "__main__":
    main(sys.argv)
