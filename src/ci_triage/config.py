"""Configuration.

- Settings: secrets and runtime knobs, read from environment variables (.env locally).
- ModelRouting: which model each agent uses, read from config/models.yaml.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, SecretStr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_PATH = PROJECT_ROOT / "config" / "models.yaml"


class Settings(BaseModel):
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    max_verifier_retries: int = Field(default=2, ge=0, le=5)
    cache_dir: Path = PROJECT_ROOT / ".cache" / "llm"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from env vars (FIELD_NAME in upper case). Empty values are ignored.

        Pass a dict in tests; by default reads os.environ. Load .env with
        `uv run --env-file .env ...` rather than from code, so nothing is implicit.
        """
        source = os.environ if env is None else env
        values = {
            name: source[name.upper()] for name in cls.model_fields if source.get(name.upper())
        }
        return cls.model_validate(values)


class AgentModel(BaseModel):
    model: str
    fallback: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    # Provider-specific request options for the primary model only, e.g. Groq's
    # reasoning_effort. Not sent to the fallback, which may not support them.
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.model.startswith(("ollama/", "ollama_chat/"))


class ModelRouting(BaseModel):
    agents: dict[str, AgentModel]
    embeddings_model: str

    def for_agent(self, name: str) -> AgentModel:
        try:
            return self.agents[name]
        except KeyError:
            known = ", ".join(sorted(self.agents))
            raise KeyError(f"no model configured for agent {name!r}; known: {known}") from None

    def local_ollama_models(self) -> set[str]:
        """Ollama model names (without provider prefix) that must be pulled locally."""
        names = [a.model for a in self.agents.values()] + [self.embeddings_model]
        return {n.split("/", 1)[1] for n in names if n.startswith(("ollama/", "ollama_chat/"))}


def load_model_routing(path: Path = DEFAULT_MODELS_PATH) -> ModelRouting:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults: dict[str, Any] = raw.get("defaults", {})
    agents = {name: AgentModel(**{**defaults, **cfg}) for name, cfg in raw["agents"].items()}
    return ModelRouting(agents=agents, embeddings_model=raw["embeddings"]["model"])
