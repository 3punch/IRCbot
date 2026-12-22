"""تست‌های ماژول صدا (STT/TTS) — هر دو مسیر محلی و بدون API."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src import audio as audio_module
from src.audio import (
    AudioError,
    _cache_dir,
    _decode_audio,
    _resolve_voice_path,
    synthesize_speech,
    transcribe_audio,
)


class _FakeWhisper:
    def __init__(self, segments=None, error=None):
        self._segments = segments if segments is not None else []
        self._error = error

    def transcribe(self, audio, language=None):
        if self._error:
            raise self._error
        return iter(self._segments), SimpleNamespace(language="fa")


class _FakePiper:
    def __init__(self, chunks=None, error=None):
        self._chunks = chunks if chunks is not None else []
        self._error = error

    def synthesize(self, text):
        if self._error:
            raise self._error
        return iter(self._chunks)


# ---------------------------------------------------------------- STT
@pytest.mark.asyncio
async def test_transcribe_success(monkeypatch):
    fake_model = _FakeWhisper(
        segments=[SimpleNamespace(text=" سلام،"), SimpleNamespace(text=" حالت چطور؟")]
    )
    monkeypatch.setattr(audio_module, "_decode_audio", lambda data: [0.0])
    monkeypatch.setattr(audio_module, "_get_whisper_model", lambda name: fake_model)

    text = await transcribe_audio(audio_bytes=b"ogg-bytes", model="small")

    assert text == "سلام، حالت چطور؟"


@pytest.mark.asyncio
async def test_transcribe_empty_bytes_raises():
    with pytest.raises(AudioError, match="خالی"):
        await transcribe_audio(audio_bytes=b"")


@pytest.mark.asyncio
async def test_transcribe_empty_text_raises(monkeypatch):
    monkeypatch.setattr(audio_module, "_decode_audio", lambda data: [0.0])
    monkeypatch.setattr(audio_module, "_get_whisper_model", lambda name: _FakeWhisper([]))

    with pytest.raises(AudioError, match="گفتاری"):
        await transcribe_audio(audio_bytes=b"x")


@pytest.mark.asyncio
async def test_transcribe_model_error_raises_audio_error(monkeypatch):
    monkeypatch.setattr(audio_module, "_decode_audio", lambda data: [0.0])
    monkeypatch.setattr(
        audio_module,
        "_get_whisper_model",
        lambda name: _FakeWhisper(error=RuntimeError("boom")),
    )

    with pytest.raises(AudioError, match="ناموفق"):
        await transcribe_audio(audio_bytes=b"x")


def test_decode_invalid_audio_raises_audio_error():
    with pytest.raises(AudioError, match="خواندن فایل صوتی"):
        _decode_audio(b"not-an-audio-file")


# ---------------------------------------------------------------- TTS
@pytest.mark.asyncio
async def test_synthesize_success(monkeypatch):
    chunk = SimpleNamespace(sample_rate=22050, audio_int16_array=[1, 2, 3])
    monkeypatch.setattr(audio_module, "_get_piper_voice", lambda voice: _FakePiper([chunk]))
    encode = MagicMock(return_value=b"OGG-DATA")
    monkeypatch.setattr(audio_module, "_encode_ogg_opus", encode)

    audio = await synthesize_speech(text="سلام دنیا", voice="fa_IR-amir-medium")

    assert audio == b"OGG-DATA"
    encode.assert_called_once()
    assert encode.call_args.args[0] == [chunk]


@pytest.mark.asyncio
async def test_synthesize_empty_text_raises():
    with pytest.raises(AudioError, match="متنی"):
        await synthesize_speech(text="   ")


@pytest.mark.asyncio
async def test_synthesize_piper_error_raises_audio_error(monkeypatch):
    monkeypatch.setattr(
        audio_module,
        "_get_piper_voice",
        lambda voice: _FakePiper(error=RuntimeError("boom")),
    )

    with pytest.raises(AudioError, match="ساخت گفتار ناموفق"):
        await synthesize_speech(text="سلام")


@pytest.mark.asyncio
async def test_synthesize_empty_chunks_raises(monkeypatch):
    monkeypatch.setattr(audio_module, "_get_piper_voice", lambda voice: _FakePiper([]))

    with pytest.raises(AudioError, match="خالی"):
        await synthesize_speech(text="سلام")


def test_resolve_voice_path_local_file(tmp_path):
    model = tmp_path / "my-voice.onnx"
    model.write_bytes(b"model")
    (tmp_path / "my-voice.onnx.json").write_text("{}", encoding="utf-8")

    model_path, config_path = _resolve_voice_path(str(model))

    assert model_path == str(model)
    assert config_path == f"{model}.json"


def test_resolve_voice_path_missing_local_file_raises(tmp_path):
    with pytest.raises(AudioError, match="پیدا نشد"):
        _resolve_voice_path(str(tmp_path / "missing.onnx"))


def test_resolve_voice_path_invalid_name_raises():
    with pytest.raises(AudioError, match="نامعتبر"):
        _resolve_voice_path("bad-name")


def test_cache_dir_honors_env(tmp_path, monkeypatch):
    custom = tmp_path / "audio-cache"
    monkeypatch.setenv("AUDIO_CACHE_DIR", str(custom))

    path = _cache_dir()

    assert path == custom
    assert path.is_dir()


@pytest.mark.asyncio
async def test_synthesize_rejects_oversize_text():
    with pytest.raises(AudioError, match="کاراکتر"):
        await synthesize_speech(text="ا" * (audio_module.MAX_TTS_CHARS + 1))


def test_configure_cache_dir_overrides_env(tmp_path, monkeypatch):
    env_dir = tmp_path / "env-cache"
    conf_dir = tmp_path / "conf-cache"
    monkeypatch.setenv("AUDIO_CACHE_DIR", str(env_dir))
    try:
        configured = audio_module.configure_cache_dir(conf_dir)
        assert configured == conf_dir
        assert audio_module._cache_dir() == conf_dir
    finally:
        audio_module.configure_cache_dir(None)
    assert audio_module._cache_dir() == env_dir
