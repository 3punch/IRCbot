"""تست‌های ماژول صدا (STT/TTS) با httpx ماک‌شده."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.audio import AudioError, synthesize_speech, transcribe_audio


def _mock_client(response=None, side_effect=None):
    """ماکِ httpx.AsyncClient به‌عنوان management context ناهمگام."""
    mock_cls = MagicMock()
    instance = MagicMock()
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=False)
    instance.post = AsyncMock(return_value=response, side_effect=side_effect)
    mock_cls.return_value = instance
    return mock_cls, instance


def _ok_response(payload=None, content=b"", status=200):
    response = MagicMock()
    response.status_code = status
    if payload is not None:
        response.json.return_value = payload
    response.content = content
    return response


# ---------------------------------------------------------------- STT
@pytest.mark.asyncio
async def test_transcribe_success():
    mock_cls, _ = _mock_client(response=_ok_response(payload={"text": "سلام، حالت چطور؟"}))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        text = await transcribe_audio(api_key="k", audio_bytes=b"ogg-bytes")
    assert text == "سلام، حالت چطور؟"


@pytest.mark.asyncio
async def test_transcribe_without_api_key_raises():
    with pytest.raises(AudioError, match="API_KEY"):
        await transcribe_audio(api_key="", audio_bytes=b"x")


@pytest.mark.asyncio
async def test_transcribe_http_error_raises():
    mock_cls, _ = _mock_client(response=_ok_response(status=500))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        with pytest.raises(AudioError, match="500"):
            await transcribe_audio(api_key="k", audio_bytes=b"x")


@pytest.mark.asyncio
async def test_transcribe_network_error_raises():
    mock_cls, _ = _mock_client(side_effect=httpx.ConnectError("down"))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        with pytest.raises(AudioError, match="ارتباط"):
            await transcribe_audio(api_key="k", audio_bytes=b"x")


@pytest.mark.asyncio
async def test_transcribe_empty_text_raises():
    mock_cls, _ = _mock_client(response=_ok_response(payload={"text": "  "}))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        with pytest.raises(AudioError, match="گفتاری"):
            await transcribe_audio(api_key="k", audio_bytes=b"x")


# ---------------------------------------------------------------- TTS
@pytest.mark.asyncio
async def test_synthesize_success():
    mock_cls, instance = _mock_client(response=_ok_response(content=b"MP3-DATA"))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        audio = await synthesize_speech(api_key="k", text="سلام دنیا")
    assert audio == b"MP3-DATA"
    # فراخوانی با بدنهٔ JSON درست انجام شده باشد
    call = instance.post.call_args
    assert call.args[0].endswith("/audio/speech")
    assert call.kwargs["json"]["input"] == "سلام دنیا"


@pytest.mark.asyncio
async def test_synthesize_without_api_key_raises():
    with pytest.raises(AudioError, match="API_KEY"):
        await synthesize_speech(api_key="", text="سلام")


@pytest.mark.asyncio
async def test_synthesize_empty_text_raises():
    with pytest.raises(AudioError, match="متنی"):
        await synthesize_speech(api_key="k", text="   ")


@pytest.mark.asyncio
async def test_synthesize_http_error_raises():
    mock_cls, _ = _mock_client(response=_ok_response(status=429))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        with pytest.raises(AudioError, match="429"):
            await synthesize_speech(api_key="k", text="سلام")


@pytest.mark.asyncio
async def test_synthesize_empty_audio_raises():
    mock_cls, _ = _mock_client(response=_ok_response(content=b""))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        with pytest.raises(AudioError, match="خالی"):
            await synthesize_speech(api_key="k", text="سلام")


# ---------------------------------------------------------------- مهلت زمانی
@pytest.mark.asyncio
@pytest.mark.parametrize(("timeout", "expected_read"), [(0, None), (180, 180.0)])
async def test_transcribe_audio_timeout_is_configurable(timeout, expected_read):
    """مهلت STT قابل تنظیم است و ۰ یعنی خواندن پاسخ بدون سقف زمانی."""
    mock_cls, _ = _mock_client(response=_ok_response(payload={"text": "سلام"}))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        await transcribe_audio(api_key="k", audio_bytes=b"x", timeout=timeout)
    read_value = mock_cls.call_args.kwargs["timeout"].read
    if expected_read is None:
        assert read_value is None
    else:
        assert read_value == expected_read


@pytest.mark.asyncio
@pytest.mark.parametrize(("timeout", "expected_read"), [(0, None), (180, 180.0)])
async def test_synthesize_speech_timeout_is_configurable(timeout, expected_read):
    """مهلت TTS قابل تنظیم است و ۰ یعنی خواندن پاسخ بدون سقف زمانی."""
    mock_cls, _ = _mock_client(response=_ok_response(content=b"MP3"))
    with patch("src.audio.httpx.AsyncClient", mock_cls):
        await synthesize_speech(api_key="k", text="سلام", timeout=timeout)
    read_value = mock_cls.call_args.kwargs["timeout"].read
    if expected_read is None:
        assert read_value is None
    else:
        assert read_value == expected_read


def test_audio_default_timeouts_are_unlimited():
    """پیش‌فرض هر دو مسیر صوتی «بدون سقف» است، نه ۶۰ ثانیه سخت‌کدشده."""
    import inspect

    assert inspect.signature(transcribe_audio).parameters["timeout"].default == 0
    assert inspect.signature(synthesize_speech).parameters["timeout"].default == 0
