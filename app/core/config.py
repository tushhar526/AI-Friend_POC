from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Friend Backend"
    environment: str = "development"
    debug: bool = False

    # IANA timezone used to interpret relative temporal expressions ("today",
    # "this Friday") against stored turn timestamps. The backend, not the LLM,
    # is the authoritative clock; timestamps stay timezone-aware in the DB.
    app_timezone: str = "Asia/Kolkata"

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5434/aifriend"

    jwt_secret: str = "change-me-to-a-long-random-string"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7

    rate_limit_per_minute: int = 60

    # Chat provider (langchain-backed): openai | anthropic | google | ollama.
    llm_provider: str = "ollama"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_max_tokens: int = 512
    llm_temperature: float = 0.7
    llm_concurrency_limit: int = 8

    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_api_key: str = ""

    google_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    google_api_key: str = ""

    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"

    embedding_provider: str = "hash"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 768

    # Vector store: pgvector (default; embeddings in Postgres) | mock | milvus.
    # Postgres remains the source of truth for memory rows; the store is the
    # semantic index that maps a query to candidate memory ids.
    vector_store_provider: str = "pgvector"
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""
    milvus_collection: str = "memories"
    milvus_dim: int = 768

    memory_retrieval_top_k: int = 8
    memory_dedup_threshold: float = 0.92
    memory_retrieval_threshold: float = 0.35

    context_recent_turns: int = 20
    context_max_tokens: int = 6000

    worker_enabled: bool = True
    demo_mode: bool = True
    demo_user_email: str = "demo@aifriend-demo.dev"

    retry_attempts: int = 3
    retry_base_delay: float = 0.5

    # Audio: speech-to-text providers
    # stt_provider: mock (offline stub) | openai (OpenAI-compatible /audio/transcriptions)
    stt_provider: str = "mock"
    stt_model: str = "whisper-1"
    stt_base_url: str = "https://api.openai.com/v1"
    stt_api_key: str = ""

    # Audio: text-to-speech providers
    # tts_provider: mock (offline stub) | gtts (Google Translate TTS)
    tts_provider: str = "gtts"
    tts_language: str = "en"

    # Maximum accepted audio upload size in bytes (STT endpoint).
    audio_max_upload_bytes: int = 10 * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
