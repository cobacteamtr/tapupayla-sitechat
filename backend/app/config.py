"""
Configuration settings for the SiteChat Platform.
Supports multiple providers for LLM, embeddings, vector store, database, storage, and cache.
"""
from functools import lru_cache
from typing import List, Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # App settings
    APP_NAME: str = "SiteChat"
    DEBUG: bool = False
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"

    # URL configurations (automatically mapped from environment variables or .env)
    BASE_URL: str = "http://localhost:8000"
    SITE_URL: str = "http://localhost:8000"
    API_URL: str = "http://localhost:8000"

    # ===========================================
    # Security Settings
    # ===========================================
    CORS_ORIGINS: str = (
        "http://localhost:3000,http://localhost:8000,http://127.0.0.1:8000,"
        "http://localhost:8015,http://127.0.0.1:8015,"
        "http://localhost:8012,http://127.0.0.1:8012,"
        "http://127.0.0.1,http://localhost,"
        "https://cobac.com.tr,https://www.cobac.com.tr,"
        "https://tapupayla.com,https://www.tapupayla.com"
    )
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ORIGIN_REGEX: str = r"^https?://127\.0\.0.1(?::\d+)?$"

    TRUSTED_HOSTS: str = "localhost,127.0.0.1,sitechat-backend-zmlt.onrender.com"

    ENABLE_SECURITY_HEADERS: bool = True
    CONTENT_SECURITY_POLICY: str = ""

    @property
    def cors_origins_list(self) -> List[str]:
        """Parse CORS_ORIGINS into a list."""
        if self.CORS_ORIGINS == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def cors_origin_regex(self) -> Optional[str]:
        """Optional regex for allowed Origins (e.g. 127.0.0.1 with any port)."""
        if not self.CORS_ORIGIN_REGEX or not str(self.CORS_ORIGIN_REGEX).strip():
            return None
        return str(self.CORS_ORIGIN_REGEX).strip()

    @property
    def content_security_policy_non_api(self) -> Optional[str]:
        """CSP for HTML routes; None when unset so the header is not sent."""
        raw = (self.CONTENT_SECURITY_POLICY or "").strip()
        return raw if raw else None

    @property
    def trusted_hosts_list(self) -> List[str]:
        """Parse TRUSTED_HOSTS into a list."""
        if self.TRUSTED_HOSTS == "*":
            return ["*"]
        return [host.strip() for host in self.TRUSTED_HOSTS.split(",") if host.strip()]

    # ===========================================
    # LLM Provider Configuration
    # ===========================================
    LLM_PROVIDER: Literal["ollama", "openai", "anthropic", "azure", "groq", "gemini", "grok"] = "groq"
    LLM_MODEL: str = "openai/gpt-oss-120b"
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1000
    OLLAMA_NUM_CTX: int = 4096

    # Provider-specific API keys & endpoints
    GEMINI_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    GROK_API_KEY: Optional[str] = None
    GROK_BASE_URL: str = "https://api.x.ai/v1"
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    AZURE_OPENAI_ENDPOINT: Optional[str] = None
    AZURE_OPENAI_API_KEY: Optional[str] = None
    AZURE_OPENAI_DEPLOYMENT: Optional[str] = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # ===========================================
    # Embeddings Provider Configuration
    # ===========================================
    EMBEDDINGS_PROVIDER: Literal["ollama", "openai", "huggingface", "gemini", "hashing"] = "hashing"
    EMBEDDINGS_MODEL: str = "hashing"

    # ===========================================
    # Vector Store Provider Configuration
    # ===========================================
    VECTOR_STORE_PROVIDER: Literal["faiss", "chroma", "pinecone", "qdrant"] = "faiss"

    FAISS_INDEX_PATH: str = "./data/faiss_index"

    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    CHROMA_COLLECTION_NAME: str = "sitechat_docs"

    PINECONE_API_KEY: Optional[str] = None
    PINECONE_INDEX: Optional[str] = None
    PINECONE_ENVIRONMENT: Optional[str] = None

    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION: str = "sitechat"

    # ===========================================
    # Database Provider Configuration
    # ===========================================
    DATABASE_PROVIDER: Literal["mongodb", "postgresql"] = "mongodb"

    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "SiteChat"

    POSTGRESQL_URL: Optional[str] = None

    # ===========================================
    # Storage Provider Configuration
    # ===========================================
    STORAGE_PROVIDER: Literal["local", "s3", "gcs"] = "local"

    LOCAL_STORAGE_PATH: str = "./data/uploads"

    S3_BUCKET: Optional[str] = None
    S3_REGION: Optional[str] = None
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None

    GCS_BUCKET: Optional[str] = None
    GCS_CREDENTIALS_PATH: Optional[str] = None

    # ===========================================
    # Cache Provider Configuration
    # ===========================================
    CACHE_PROVIDER: Literal["memory", "redis"] = "memory"

    REDIS_URL: Optional[str] = None
    CACHE_TTL: int = 300

    # ===========================================
    # Auth settings
    # ===========================================
    JWT_SECRET: str = Field(default="CHANGE-THIS-SECRET-IN-PRODUCTION")
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_HOURS: int = 24

    ADMIN_EMAIL: str = "admin@example.com"
    ADMIN_PASSWORD: str = ""

    MIN_PASSWORD_LENGTH: int = 8
    REQUIRE_PASSWORD_COMPLEXITY: bool = True

    @property
    def is_jwt_secret_secure(self) -> bool:
        insecure_defaults = [
            "your-super-secret-key-change-in-production",
            "CHANGE-THIS-SECRET-IN-PRODUCTION",
            "secret",
            "changeme",
            "",
        ]
        return (
            self.JWT_SECRET not in insecure_defaults
            and len(self.JWT_SECRET) >= 32
        )

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production" and not self.DEBUG

    # ===========================================
    # RAG settings
    # ===========================================
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    RETRIEVAL_K: int = 3
    RAG_RETRIEVAL_OVERSAMPLE: int = 2
    RAG_CONTEXT_CHUNK_MAX_CHARS: int = 900
    CHAT_HISTORY_MAX_MESSAGES: int = 4
    CHAT_HISTORY_MESSAGE_MAX_CHARS: int = 350
    CHAT_SPECULATIVE_PREFETCH: bool = True

    # ===========================================
    # Crawler settings
    # ===========================================
    MAX_PAGES: int = 100
    CRAWL_DELAY: float = 1.0

    # ===========================================
    # Rate limiting
    # ===========================================
    RATE_LIMIT_REQUESTS: int = 20
    RATE_LIMIT_WINDOW: int = 60

    # ===========================================
    # Conversation settings
    # ===========================================
    CONVERSATION_WINDOW_SIZE: int = 10

    # ===========================================
    # Backward Compatibility Aliases
    # ===========================================
    @property
    def MONGODB_URI(self) -> str:
        return self.MONGODB_URL

    @property
    def MONGODB_DB_NAME(self) -> str:
        return self.MONGODB_DB

    @property
    def SECRET_KEY(self) -> str:
        return self.JWT_SECRET

    @property
    def OLLAMA_MODEL(self) -> str:
        return self.LLM_MODEL

    @property
    def OLLAMA_EMBEDDING_MODEL(self) -> str:
        return self.EMBEDDINGS_MODEL

    class Config:
        env_file = ".env"
        extra = "allow"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
