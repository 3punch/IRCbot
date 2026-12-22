import pytest

from src.config import Settings


def test_default_settings(monkeypatch):
    monkeypatch.delenv("NUM_CTX", raising=False)
    monkeypatch.delenv("MAX_TOKENS", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("TEMPERATURE", raising=False)
    monkeypatch.delenv("DEFAULT_PERSONA", raising=False)
    monkeypatch.delenv("MAX_HISTORY_TURNS", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    settings = Settings(_env_file=None)
    assert settings.ollama_host == "http://127.0.0.1:11434"
    assert settings.model_name == "hf.co/igorls/gemma-4-12B-it-heretic-GGUF:Q4_K_M"
    assert settings.temperature == 0.4
    assert settings.max_tokens == 2048
    assert settings.num_ctx == 8192
    assert settings.max_history_turns == 15
    assert settings.default_persona == "general"
    assert settings.show_thinking is False


def test_settings_trailing_slash_strip(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    settings = Settings(ollama_host="http://localhost:11434/", _env_file=None)
    assert settings.ollama_host == "http://localhost:11434"


def test_settings_custom_values(monkeypatch):
    monkeypatch.delenv("NUM_CTX", raising=False)
    monkeypatch.delenv("MAX_TOKENS", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    settings = Settings(
        telegram_bot_token="test-token",
        model_name="deepseek-r1:8b",
        temperature=0.3,
        max_tokens=4096,
        max_history_turns=10,
        _env_file=None,
    )
    assert settings.telegram_bot_token == "test-token"
    assert settings.model_name == "deepseek-r1:8b"
    assert settings.temperature == 0.3
    assert settings.max_tokens == 4096
    assert settings.max_history_turns == 10


def test_new_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.max_saved_sessions == 5000
    assert settings.irc_allowed_nicks == ""
    assert settings.run_duration_minutes == 0.0
    # نگهبان سن پیام: ۹۰ دقیقه — خالی‌ماندن بین دو Job (~۲۰ دقیقه) + بدترین setup (۴۰ دقیقه)
    assert settings.max_update_age_seconds == 86400


def test_settings_reject_negative_limits():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(run_duration_minutes=-5, _env_file=None)
    with pytest.raises(ValidationError):
        Settings(max_saved_sessions=-1, _env_file=None)


def test_audio_and_rag_defaults():
    settings = Settings(_env_file=None)
    assert settings.audio_cache_dir == "~/.cache/ircbot"
    assert settings.rag_max_chunks == 2000
    assert settings.log_level == "INFO"


def test_validation_rejects_bad_values():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(irc_port=70000, _env_file=None)
    assert Settings(log_level="debug", _env_file=None).log_level == "DEBUG"
