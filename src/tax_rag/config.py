"""Application settings, read from RAG_* environment variables."""

from dotenv import find_dotenv, load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MissingSettingError(RuntimeError):
    """A setting required by the current operation is not configured."""


class Settings(BaseSettings):
    # An empty value (`RAG_LLM=`) counts as unset.
    model_config = SettingsConfigDict(env_prefix="RAG_", env_ignore_empty=True)

    # Models have no defaults: a forgotten variable must not start a paid model.
    llm: str | None = None
    embeddings: str | None = None
    reranker: str = "none"

    # US dollars per million tokens. It belongs to the model, so it is set next to it.
    embeddings_price: float | None = None
    # The same for language models: {"provider:model": {"input": .., "cached": .., "output": ..}}
    llm_prices: dict[str, dict[str, float]] = Field(default_factory=dict)
    # US dollars for the whole project. Paid requests stop before the total exceeds it.
    budget: float | None = None

    # Collections in the database to search, separated by commas: one revision of each law.
    collections: str | None = None

    # Contains a password, so it is masked in logs and saved run configs.
    database_url: SecretStr | None = None

    def require(self, name: str) -> str:
        """Return the setting, or raise an error that names the missing variable."""
        value = getattr(self, name)
        if value is None:
            raise MissingSettingError(
                f"RAG_{name.upper()} is not set. Add it to .env (see .env.example)."
            )
        return value.get_secret_value() if isinstance(value, SecretStr) else str(value)


def load_settings() -> Settings:
    """Load .env into the process environment, then read the settings.

    Provider keys such as OPENAI_API_KEY must be in the environment because
    LangChain integrations look for them there. Existing variables win over .env.
    """
    load_dotenv(find_dotenv(usecwd=True))
    return Settings()
