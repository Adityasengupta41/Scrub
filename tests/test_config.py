from pathlib import Path

import pytest

from ytrag.config import ConfigError, Settings, load_settings

ENV_NAMES = [
    "GROQ_API_KEY",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "JINA_API_KEY",
    "SUPADATA_API_KEY",
    "QDRANT_MODE",
    "QDRANT_URL",
    "QDRANT_API_KEY",
]


@pytest.fixture
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run in an empty folder with no real settings in the environment."""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path / ".env"


def test_local_mode_needs_no_qdrant_keys(env_file: Path) -> None:
    env_file.write_text("QDRANT_URL=\nQDRANT_API_KEY=\n", encoding="utf-8")
    settings = load_settings()
    assert settings.qdrant_mode == "local"
    assert settings.qdrant_url is None
    assert settings.qdrant_api_key is None


def test_cloud_mode_names_missing_qdrant_vars_without_values(env_file: Path) -> None:
    env_file.write_text(
        "QDRANT_MODE=cloud\nQDRANT_URL=\nQDRANT_API_KEY=very-secret-value\nGROQ_API_KEY=gsk-abc\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as caught:
        load_settings()
    message = str(caught.value)
    assert "QDRANT_URL" in message
    assert "QDRANT_API_KEY" not in message
    assert "very-secret-value" not in message
    assert "gsk-abc" not in message


def test_cloud_mode_with_both_qdrant_vars_loads(env_file: Path) -> None:
    env_file.write_text(
        "QDRANT_MODE=cloud\nQDRANT_URL=https://example.qdrant.io\nQDRANT_API_KEY=k\n",
        encoding="utf-8",
    )
    settings = load_settings()
    assert settings.require("qdrant_url") == "https://example.qdrant.io"
    assert settings.require("qdrant_api_key") == "k"


def test_invalid_mode_names_the_variable(env_file: Path) -> None:
    env_file.write_text("QDRANT_MODE=clowd\nJINA_API_KEY=jina-secret\n", encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_settings()
    assert "QDRANT_MODE" in str(caught.value)
    assert "jina-secret" not in str(caught.value)


def test_empty_key_in_env_file_counts_as_missing(env_file: Path) -> None:
    env_file.write_text("GROQ_API_KEY=\n", encoding="utf-8")
    settings = load_settings()
    with pytest.raises(ConfigError, match="GROQ_API_KEY is not set"):
        settings.require("groq_api_key")


def test_require_returns_plain_value_and_repr_hides_it(env_file: Path) -> None:
    env_file.write_text("JINA_API_KEY=jina-secret\n", encoding="utf-8")
    settings = load_settings()
    assert settings.require("jina_api_key") == "jina-secret"
    assert "jina-secret" not in repr(settings)


def test_model_names_have_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.embed_model == "@cf/baai/bge-m3"
    assert settings.rerank_model == "jina-reranker-v3.5"
    assert settings.rerank_fallback_model == "@cf/baai/bge-reranker-base"
    assert settings.llm_model == "openai/gpt-oss-120b"


def test_supadata_is_optional(env_file: Path) -> None:
    env_file.write_text("SUPADATA_API_KEY=\n", encoding="utf-8")
    assert load_settings().supadata_api_key is None
