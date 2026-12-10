"""Settings (.env + config.yaml), JSON logging and shared data models."""

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

CONFIG_PATH = Path("config.yaml")


# --------------------------------------------------------------------------- settings


class EmbeddingConfig(BaseModel):
    model: str
    dim: int


class ChunkingConfig(BaseModel):
    max_tokens: int
    overlap_tokens: int


class RetrievalConfig(BaseModel):
    dense_k: int
    bm25_k: int
    rrf_k: int
    rerank_top_n: int
    rerank_model: str


class ScopeConfig(BaseModel):
    threshold: float


class LLMModel(BaseModel):
    provider: str
    model: str


class LLMConfig(BaseModel):
    primary: LLMModel
    fallback: LLMModel
    temperature: float
    max_tokens: int
    timeout_s: int


class PineconeConfig(BaseModel):
    index: str
    namespace: str


class APIConfig(BaseModel):
    rate_limit: str
    max_question_chars: int
    history_turns: int


class Settings(BaseSettings):
    """Secrets come from the environment (.env); everything else from config.yaml."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # secrets (environment)
    env: str = "dev"
    api_key: str = ""
    pinecone_api_key: str = ""
    groq_api_key: str = ""
    google_api_key: str = ""

    # config.yaml
    embedding: EmbeddingConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    scope: ScopeConfig
    llm: LLMConfig
    pinecone: PineconeConfig
    api: APIConfig


def load_settings(config_path: Path = CONFIG_PATH) -> Settings:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return Settings(**config)


@lru_cache
def get_settings() -> Settings:
    """The one settings object, created once and shared by every module."""
    return load_settings()


# --------------------------------------------------------------------------- logging


class JsonFormatter(logging.Formatter):
    """One JSON object per log line, with any extra fields passed to the logger."""

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "steps_ms", "question"):
            if hasattr(record, key):
                data[key] = getattr(record, key)
        return json.dumps(data, ensure_ascii=False)


def setup_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


# --------------------------------------------------------------------------- data models


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    history: list[Turn] = Field(default_factory=list)


class Source(BaseModel):
    article: str
    title: str
    page: int | None = None
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    in_scope: bool
    latency_ms: dict[str, float]
