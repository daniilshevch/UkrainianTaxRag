# Design decisions

Each entry records the decision, the alternatives and the reason for the choice.

## 1. Raw data stays out of git

- **Date:** 2026-12-28
- **Decision:** `data/` and `research/raw/` are ignored. The repository holds only code, notes and metrics.
- **Alternatives:** commit the raw files; use Git LFS.
- **Why:** the UNLP 2026 dataset has no license, so it must not be redistributed. The Tax Code HTML is about 8 MB per revision and can be downloaded again from the official API.

## 2. Model names live in the environment, not in code

- **Date:** 2026-12-28
- **Decision:** `RAG_LLM` and `RAG_EMBEDDINGS` have no default in code. Development values are listed in `.env.example`. Code that needs a model fails with a clear error if the variable is missing.
- **Alternatives:** defaults in `config.py`.
- **Why:** a forgotten variable cannot silently start a paid model, and every evaluation run states its models explicitly. The cost is one extra setup step: copying `.env.example` to `.env`.

## 3. Provider API keys are loaded with `load_dotenv()`

- **Date:** 2026-12-28
- **Decision:** `.env` is loaded into the process environment at startup, where LangChain integrations look for keys such as `OPENAI_API_KEY`.
- **Alternatives:** a separate `Settings` field for each provider key.
- **Why:** `pydantic-settings` reads `.env` only into its own object, so LangChain would not see the key. With `load_dotenv()`, switching providers needs no code change.
