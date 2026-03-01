from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Active provider + shared generation parameters                       #
    # ------------------------------------------------------------------ #
    llm_provider: Literal["ollama", "groq", "anthropic", "openai", "gemini"] = "ollama"

    # When set, overrides the provider-specific *_MODEL default.
    llm_model: str = ""

    llm_temperature: float = 0.7
    llm_max_tokens: int = 4096

    # ------------------------------------------------------------------ #
    # Ollama (local)                                                        #
    # ------------------------------------------------------------------ #
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # ------------------------------------------------------------------ #
    # Groq                                                                  #
    # ------------------------------------------------------------------ #
    groq_api_key: str = ""
    groq_model: str = "llama-3.2-90b-text-preview"

    # ------------------------------------------------------------------ #
    # Anthropic                                                             #
    # ------------------------------------------------------------------ #
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"

    # ------------------------------------------------------------------ #
    # OpenAI                                                                #
    # ------------------------------------------------------------------ #
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    # ------------------------------------------------------------------ #
    # Google Gemini                                                         #
    # ------------------------------------------------------------------ #
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    # ------------------------------------------------------------------ #
    # FastAPI                                                               #
    # ------------------------------------------------------------------ #
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ------------------------------------------------------------------ #
    # Logging                                                               #
    # ------------------------------------------------------------------ #
    log_level: str = "INFO"

    # ------------------------------------------------------------------ #
    # Validators                                                            #
    # ------------------------------------------------------------------ #
    @model_validator(mode="after")
    def _check_api_keys(self) -> "Settings":
        required: dict[str, str] = {
            "groq": self.groq_api_key,
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "gemini": self.gemini_api_key,
        }
        key = required.get(self.llm_provider, "local")
        if key == "":
            raise ValueError(
                f"LLM_PROVIDER={self.llm_provider!r} requires a non-empty API key. "
                f"Set {self.llm_provider.upper()}_API_KEY in your .env file."
            )
        return self

    # ------------------------------------------------------------------ #
    # Convenience                                                           #
    # ------------------------------------------------------------------ #
    @property
    def model_name(self) -> str:
        """Return the active model string.

        Respects LLM_MODEL when explicitly set; otherwise falls back to
        the provider-specific default (e.g. OLLAMA_MODEL, GROQ_MODEL, …).
        """
        if self.llm_model:
            return self.llm_model
        return {
            "ollama": self.ollama_model,
            "groq": self.groq_model,
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
            "gemini": self.gemini_model,
        }[self.llm_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()
