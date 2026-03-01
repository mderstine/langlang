import pytest
from pydantic import ValidationError
from src.config import Settings


def _make(**overrides) -> Settings:
    """Construct Settings without reading .env, applying overrides."""
    base = dict(
        llm_provider="ollama",
        ollama_model="llama3.2",
        ollama_base_url="http://localhost:11434",
        groq_api_key="",
        anthropic_api_key="",
        openai_api_key="",
    )
    base.update(overrides)
    return Settings.model_construct(**base)


# ── model_name property ────────────────────────────────────────────────────

def test_model_name_returns_provider_default():
    s = _make(llm_provider="ollama", llm_model="", ollama_model="llama3.2")
    assert s.model_name == "llama3.2"


def test_model_name_override_wins():
    s = _make(llm_provider="ollama", llm_model="mistral", ollama_model="llama3.2")
    assert s.model_name == "mistral"


def test_model_name_anthropic_default():
    s = _make(llm_provider="anthropic", llm_model="", anthropic_model="claude-sonnet-4-20250514")
    assert s.model_name == "claude-sonnet-4-20250514"


def test_model_name_groq_default():
    s = _make(llm_provider="groq", llm_model="", groq_model="llama-3.2-90b-text-preview")
    assert s.model_name == "llama-3.2-90b-text-preview"


def test_model_name_openai_default():
    s = _make(llm_provider="openai", llm_model="", openai_model="gpt-4o")
    assert s.model_name == "gpt-4o"


# ── validator: API key check ───────────────────────────────────────────────

def test_missing_anthropic_key_raises():
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        Settings(llm_provider="anthropic", anthropic_api_key="")


def test_missing_groq_key_raises():
    with pytest.raises(ValidationError, match="GROQ_API_KEY"):
        Settings(llm_provider="groq", groq_api_key="")


def test_missing_openai_key_raises():
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        Settings(llm_provider="openai", openai_api_key="")


def test_ollama_requires_no_key():
    # Should not raise — ollama is local, no key needed
    s = Settings(llm_provider="ollama")
    assert s.llm_provider == "ollama"


def test_anthropic_key_present_passes():
    s = Settings(llm_provider="anthropic", anthropic_api_key="sk-ant-test")
    assert s.model_name == "claude-sonnet-4-20250514"


# ── field defaults ─────────────────────────────────────────────────────────

def test_generation_defaults():
    s = Settings(llm_provider="ollama")
    assert s.llm_temperature == 0.7
    assert s.llm_max_tokens == 4096


def test_invalid_provider_raises():
    with pytest.raises(ValidationError):
        Settings(llm_provider="bedrock")
