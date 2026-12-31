"""Application configuration loaded from environment variables."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_FAST_MODEL: str = "gemini-2.5-flash-lite"  # routing, rewriting, grading

    # Search
    TAVILY_API_KEY: str = ""

    # Vector DB
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION: str = "research_documents"

    # Embeddings
    EMBEDDING_MODEL: str = "gemini-embedding-2"
    EMBEDDING_DIM: int = 768

    # RAG
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120
    TOP_K: int = 5
    RETRIEVAL_THRESHOLD: float = 0.35

    # App
    APP_NAME: str = "Agentic Research Assistant"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_MB: int = 25
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"


    # Tool layer
    TOOL_BACKEND: str = "mcp"          # "mcp" (separate MCP server process) or "local"
    TOOL_MAX_TURNS: int = 6            # model turns that may emit tool calls
    TOOL_DEADLINE_S: float = 45.0      # wall clock for the whole tool loop
    TOOL_MAX_CALLS: int = 12           # total tool calls per request

    # Web search backend: "auto" (Tavily if a key is set), "cassette" (replay)
    WEB_SEARCH_BACKEND: str = "auto"
    WEB_SEARCH_CASSETTE: str = "eval/cassettes/web_search.json"

    # Retrieval pipeline switches, so every upgrade can be measured on its own
    RAG_HYBRID: bool = True            # dense + BM25 with reciprocal rank fusion
    RAG_QUERY_REWRITE: bool = True     # rewrite/decompose the query before retrieval
    RAG_CONTEXTUAL: bool = True        # prepend a context line to each chunk at index time
    RAG_RERANK: str = "onnx"           # "onnx" (local cross-encoder), "gemini", "none"
    RAG_CORRECTION: str = "crag"       # "off", "grade" (drop irrelevant), "crag" (re-retrieve)
    RAG_COMPRESS: bool = True          # extractive compression before the model sees chunks
    RAG_COMPRESS_MAX_CHARS: int = 600  # per-chunk budget after compression
    RAG_SEMANTIC_CACHE: bool = False   # answer cache keyed by query embedding
    RAG_SEMANTIC_CACHE_THRESHOLD: float = 0.96
    ONNX_RERANKER_PATH: str = "models/ce-minilm-l6/onnx/model.onnx"

    # Agent control
    MAX_CRITIC_RETRIES: int = 2

    # LangSmith
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "AgenticResearchAssistant"

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.CORS_ORIGINS.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()

    import os

    if settings.LANGSMITH_TRACING and settings.LANGSMITH_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGSMITH_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    return settings