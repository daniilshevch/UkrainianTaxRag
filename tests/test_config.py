import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tax_rag.config import MissingSettingError, Settings, load_settings

ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Hide the developer's real .env and variables, and undo load_dotenv() changes."""
    monkeypatch.chdir(tmp_path)
    clean = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("RAG_") and key.upper() != "OPENAI_API_KEY"
    }
    with patch.dict(os.environ, clean, clear=True):
        yield


def test_reads_prefixed_variables(monkeypatch):
    monkeypatch.setenv("RAG_LLM", "provider:model")
    assert Settings().llm == "provider:model"


def test_models_have_no_defaults():
    settings = Settings()
    assert settings.llm is None
    assert settings.embeddings is None
    assert settings.reranker == "none"


@pytest.mark.parametrize("value", [None, ""])
def test_require_names_the_missing_variable(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("RAG_LLM", value)
    with pytest.raises(MissingSettingError, match="RAG_LLM"):
        Settings().require("llm")


def test_database_password_is_masked_but_available(monkeypatch):
    url = "postgresql://user:hunter2@localhost/db"
    monkeypatch.setenv("RAG_DATABASE_URL", url)
    settings = Settings()
    assert "hunter2" not in repr(settings)
    assert "hunter2" not in settings.model_dump_json()
    assert settings.require("database_url") == url


def test_dotenv_exports_provider_keys(tmp_path):
    (tmp_path / ".env").write_text("RAG_LLM=provider:model\nOPENAI_API_KEY=test-key\n")
    assert load_settings().llm == "provider:model"
    assert os.environ["OPENAI_API_KEY"] == "test-key"


def test_environment_wins_over_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("RAG_LLM=from:dotenv\n")
    monkeypatch.setenv("RAG_LLM", "from:environment")
    assert load_settings().llm == "from:environment"


def test_env_example_covers_all_settings(tmp_path):
    (tmp_path / ".env").write_text(ENV_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    settings = load_settings()
    for name in Settings.model_fields:
        assert settings.require(name)
