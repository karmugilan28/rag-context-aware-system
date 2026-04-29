"""
ContextForge RAG — Centralised Configuration
All settings are driven by environment variables (via .env file).
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Application-wide settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ───────────────────────────────────────────────────────────────────
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    llm_model: str = Field(default="gemini-2.0-flash", description="LLM model name")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_output_tokens: int = Field(default=2048)

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model",
    )
    embedding_dimension: int = Field(default=384)

    # ── Vector Store ──────────────────────────────────────────────────────────
    faiss_index_path: str = Field(default="./data/faiss_index")
    faiss_index_name: str = Field(default="contextforge")

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = Field(default=512, description="Target chunk size in tokens")
    chunk_overlap: int = Field(default=64, description="Overlap between chunks")
    min_chunk_size: int = Field(default=100, description="Minimum chunk size")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    top_k_retrieval: int = Field(default=10, description="Initial top-k candidates")
    top_k_rerank: int = Field(default=4, description="Final top-k after reranking")
    hybrid_alpha: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Semantic weight (0=keyword only, 1=semantic only)",
    )
    relevance_threshold: float = Field(
        default=0.30, description="Minimum relevance score to include a chunk"
    )

    # ── Context / MCP ─────────────────────────────────────────────────────────
    max_context_tokens: int = Field(default=6000)
    system_context_tokens: int = Field(default=500)
    user_context_tokens: int = Field(default=1000)
    retrieved_context_tokens: int = Field(default=4000)
    max_conversation_turns: int = Field(default=20)
    compression_threshold: float = Field(
        default=0.85, description="Compress context when budget usage exceeds this"
    )

    # ── MongoDB ───────────────────────────────────────────────────────────────
    mongodb_uri: str = Field(default="mongodb://localhost:27017")
    mongodb_db_name: str = Field(default="contextforge")
    use_memory_fallback: bool = Field(default=True)

    # ── Server ────────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    debug: bool = Field(default=False)
    cors_origins: str = Field(
        default="http://localhost:5173,http://localhost:3000"
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]

    # ── Guardrails ────────────────────────────────────────────────────────────
    max_input_length: int = Field(default=4096)
    min_confidence_score: float = Field(default=0.4)
    enable_hallucination_detection: bool = Field(default=True)
    enable_output_filtering: bool = Field(default=True)

    # ── Observability ─────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="json")
    metrics_enabled: bool = Field(default=True)
    trace_enabled: bool = Field(default=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
