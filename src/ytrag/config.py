"""Settings read from the environment and `.env`."""

from typing import Literal

from pydantic import SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """A setting is missing or invalid. The message names the variable, never its value."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    groq_api_key: SecretStr | None = None
    cloudflare_account_id: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    jina_api_key: SecretStr | None = None
    supadata_api_key: SecretStr | None = None  # without it, a blocked video needs a pasted text

    qdrant_mode: Literal["local", "cloud"] = "local"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None

    embed_model: str = "@cf/baai/bge-m3"
    rerank_model: str = "jina-reranker-v3.5"
    rerank_fallback_model: str = "@cf/baai/bge-reranker-base"
    llm_model: str = "openai/gpt-oss-120b"

    @model_validator(mode="after")
    def _cloud_needs_qdrant_keys(self) -> "Settings":
        if self.qdrant_mode != "cloud":
            return self
        missing = [
            name
            for name, value in (
                ("QDRANT_URL", self.qdrant_url),
                ("QDRANT_API_KEY", self.qdrant_api_key),
            )
            if value is None
        ]
        if missing:
            raise ValueError(f"{' and '.join(missing)} must be set when QDRANT_MODE=cloud")
        return self

    def require(self, field: str) -> str:
        """Return a setting's plain value, or raise ConfigError naming the variable."""
        value = getattr(self, field)
        if value is None:
            raise ConfigError(f"{field.upper()} is not set. Add it to .env.")
        return value.get_secret_value() if isinstance(value, SecretStr) else value


def load_settings() -> Settings:
    """Build Settings, turning validation errors into a ConfigError that shows no values."""
    try:
        return Settings()
    except ValidationError as exc:
        problems = []
        for error in exc.errors(include_input=False, include_url=False):
            name = "_".join(str(part) for part in error["loc"]).upper()
            message = error["msg"].removeprefix("Value error, ")
            problems.append(f"{name}: {message}" if name else message)
        # `from None`: the chained ValidationError would print the raw input, keys included.
        raise ConfigError("; ".join(problems)) from None
