import pytest
from unittest.mock import patch, MagicMock
from src.llm_router import get_llm


def test_get_llm_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_llm(provider="bogus")


@patch("src.llm_router.ChatAnthropic")
def test_get_llm_anthropic(mock_cls):
    mock_cls.return_value = MagicMock()
    llm = get_llm(provider="anthropic", model="claude-haiku-4-5-20251001")
    mock_cls.assert_called_once()
    assert llm is mock_cls.return_value


@patch("src.llm_router.ChatGroq")
def test_get_llm_groq(mock_cls):
    mock_cls.return_value = MagicMock()
    llm = get_llm(provider="groq", model="llama-3.1-8b-instant")
    mock_cls.assert_called_once()
    assert llm is mock_cls.return_value


@patch("src.llm_router.ChatOllama")
def test_get_llm_ollama(mock_cls):
    mock_cls.return_value = MagicMock()
    llm = get_llm(provider="ollama", model="llama3")
    mock_cls.assert_called_once()
    assert llm is mock_cls.return_value


@patch("src.llm_router.ChatOpenAI")
def test_get_llm_openai(mock_cls):
    mock_cls.return_value = MagicMock()
    llm = get_llm(provider="openai", model="gpt-4o-mini")
    mock_cls.assert_called_once()
    assert llm is mock_cls.return_value


@patch("src.llm_router.ChatOllama")
def test_get_llm_passes_temperature_and_max_tokens(mock_cls):
    mock_cls.return_value = MagicMock()
    get_llm(provider="ollama", model="llama3", temperature=0.1, max_tokens=512)
    _, kwargs = mock_cls.call_args
    assert kwargs["temperature"] == 0.1
    assert kwargs["num_predict"] == 512
