"""Runtime configuration. Every value can be overridden by an environment variable or .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # SQLite by default. For PostgreSQL: postgresql+psycopg://user:password@host:5432/router
    database_url: str = "sqlite:///./router.db"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8000"]

    small_model: str = "qwen2.5-1.5b-local"
    # Empty means: a measured frontier model if one was recorded, otherwise the assumed ceiling.
    frontier_model: str = ""

    # Business assumption behind the default routing threshold: what one wrong answer costs.
    error_cost_usd: float = 0.05

    # Live mode only. The Anthropic SDK reads its own credentials from the environment.
    mistral_api_key: str = ""
    openai_compatible_base_url: str = "http://localhost:11434/v1"
    openai_compatible_model: str = "qwen2.5:7b"


@lru_cache
def get_settings() -> Settings:
    return Settings()
