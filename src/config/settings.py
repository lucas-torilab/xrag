from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    unstructured_api_key: str | None = None
    unstructured_api_url: str | None = None
    openai_api_key: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings loaded from environment and `.env`.

    Returns:
        The cached settings instance.
    """
    return Settings()
