from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src import llm as llm_module
from src.llm import (
    LLMError,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    _stream_ollama,
    chat_generate,
    check_ollama_health,
    extract_thinking,
    get_available_models,
    iter_ollama_deltas,
    iter_openai_sse_deltas,
    ollama_stats,
    stream_generate,
    strip_thinking_partial,
)


def test_extract_thinking_with_think_tags():
    raw = "<think>ابتدا باید مسئله را به اجزای کوچک‌تر تقسیم کنیم.</think>پاسخ نهایی مسئله ۲ است."
    thinking, answer = extract_thinking(raw)
    assert thinking == "ابتدا باید مسئله را به اجزای کوچک‌تر تقسیم کنیم."
    assert answer == "پاسخ نهایی مسئله ۲ است."


def test_extract_thinking_without_think_tags():
    raw = "این یک پاسخ بدون استدلال مجزاست."
    thinking, answer = extract_thinking(raw)
    assert thinking is None
    assert answer == "این یک پاسخ بدون استدلال مجزاست."


def test_extract_thinking_empty():
    thinking, answer = extract_thinking("")
    assert thinking is None
    assert answer == ""


@pytest.mark.asyncio
async def test_check_ollama_health_success():
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = httpx.Response(200)
        is_healthy = await check_ollama_health("http://localhost:11434")
        assert is_healthy is True


@pytest.mark.asyncio
async def test_check_ollama_health_failure():
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.side_effect = httpx.ConnectError("Connection refused")
        is_healthy = await check_ollama_health("http://localhost:11434")
        assert is_healthy is False


@pytest.mark.asyncio
async def test_get_available_models():
    mock_payload = {
        "models": [
            {"name": "qwen2.5:14b", "size": 9000000},
            {"name": "deepseek-r1:8b", "size": 5000000},
        ]
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = httpx.Response(200, json=mock_payload)
        models = await get_available_models("http://localhost:11434")
        assert models == ["deepseek-r1:8b", "qwen2.5:14b"]


@pytest.mark.asyncio
async def test_chat_generate_success():
    mock_response_data = {
        "message": {
            "role": "assistant",
            "content": "<think>در حال بررسی...</think>درود! چطور می‌توانم کمکتان کنم؟",
        },
        "total_duration": 1500000000,
        "prompt_eval_count": 10,
        "eval_count": 25,
    }
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = httpx.Response(200, json=mock_response_data)
        answer, thinking, stats = await chat_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
        )
        assert answer == "درود! چطور می‌توانم کمکتان کنم؟"
        assert thinking == "در حال بررسی..."
        assert stats["total_duration_ms"] == 1500
        assert stats["eval_count"] == 25


@pytest.mark.asyncio
async def test_chat_generate_model_not_found():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = httpx.Response(404, text="model not found")
        with pytest.raises(OllamaModelNotFoundError):
            await chat_generate(
                host="http://localhost:11434",
                model="nonexistent-model",
                messages=[{"role": "user", "content": "سلام"}],
            )


@pytest.mark.asyncio
async def test_chat_generate_connection_error():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = httpx.ConnectError("Failed to connect")
        with pytest.raises(OllamaConnectionError):
            await chat_generate(
                host="http://localhost:11434",
                model="qwen2.5:14b",
                messages=[{"role": "user", "content": "سلام"}],
            )


@pytest.mark.asyncio
async def test_chat_generate_timeout():
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = httpx.ReadTimeout("Timeout")
        with pytest.raises(OllamaTimeoutError):
            await chat_generate(
                host="http://localhost:11434",
                model="qwen2.5:14b",
                messages=[{"role": "user", "content": "سلام"}],
                timeout=1,
            )


@pytest.mark.asyncio
async def test_chat_generate_api_success():
    api_mock_data = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "پاسخ سریع با هوش ابری!",
                }
            }
        ]
    }
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = httpx.Response(200, json=api_mock_data)
        answer, thinking, stats = await chat_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
            api_key="gsk_test123",
            api_model="llama-3.3-70b-versatile",
        )
        assert answer == "پاسخ سریع با هوش ابری!"
        assert stats["source"] == "api"


# ---------------------------------------------------------------- استریم


async def _as_lines(items: list[str]):
    for item in items:
        yield item


OPEN_THINK = chr(60) + "think" + chr(62)
CLOSE_THINK = chr(60) + "/think" + chr(62)


def test_strip_thinking_partial_removes_closed_blocks():
    raw = f"متن اول{OPEN_THINK}استدلال{CLOSE_THINK}متن دوم"
    assert strip_thinking_partial(raw) == "متن اولمتن دوم"


def test_strip_thinking_partial_hides_unfinished_block():
    # مدل هنوز داخل بلوک تفکر است؛ نباید تگ خام به کاربر برسد
    raw = f"مقدمه{OPEN_THINK}در حال استدلال"
    assert strip_thinking_partial(raw) == "مقدمه"
    assert strip_thinking_partial("") == ""
    assert strip_thinking_partial("بدون تفکر") == "بدون تفکر"


@pytest.mark.asyncio
async def test_iter_ollama_deltas_parses_ndjson():
    lines = [
        '{"message": {"content": "سلام"}}',
        "",
        '{"message": {"content": " دنیا"}, "done": false}',
        '{"done": true}',
        "خط نامعتبر",
    ]
    deltas = [delta async for delta in iter_ollama_deltas(_as_lines(lines))]
    assert deltas == ["سلام", " دنیا"]


@pytest.mark.asyncio
async def test_iter_openai_sse_deltas_stops_at_done():
    lines = [
        'data: {"choices": [{"delta": {"content": "سلام"}}]}',
        "data: [DONE]",
        'data: {"choices": [{"delta": {"content": " دنیا"}}]}',
    ]
    deltas = [delta async for delta in iter_openai_sse_deltas(_as_lines(lines))]
    assert deltas == ["سلام"]


@pytest.mark.asyncio
async def test_stream_generate_falls_back_to_ollama(monkeypatch):
    async def failing_api(*args, **kwargs):
        raise LLMError("api down")
        yield ""  # pragma: no cover

    async def fake_ollama(*args, **kwargs):
        yield "از اولاما"

    monkeypatch.setattr(llm_module, "_stream_api", failing_api)
    monkeypatch.setattr(llm_module, "_stream_ollama", fake_ollama)

    deltas = [
        delta
        async for delta in stream_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
            api_key="gsk_test123",
        )
    ]
    assert deltas == ["از اولاما"]


@pytest.mark.asyncio
async def test_stream_generate_does_not_restart_after_partial_output(monkeypatch):
    async def broken_api(*args, **kwargs):
        yield "نیمه"
        raise LLMError("قطع شد")

    async def fake_ollama(*args, **kwargs):
        yield "نباید اجرا شود"

    monkeypatch.setattr(llm_module, "_stream_api", broken_api)
    monkeypatch.setattr(llm_module, "_stream_ollama", fake_ollama)

    with pytest.raises(LLMError):
        [
            delta
            async for delta in stream_generate(
                host="http://localhost:11434",
                model="qwen2.5:14b",
                messages=[{"role": "user", "content": "سلام"}],
                api_key="gsk_test123",
            )
        ]


def _patch_streaming_client(monkeypatch, handler) -> None:
    """جایگزینی AsyncClient با یک MockTransport تا جریان NDJSON قابل تست باشد."""
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        "src.llm.httpx.AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )


@pytest.mark.asyncio
async def test_stream_ollama_reads_ndjson(monkeypatch):
    body = '{"message": {"content": "سلام"}}\n{"done": true}\n'.encode()
    _patch_streaming_client(monkeypatch, lambda request: httpx.Response(200, content=body))

    deltas = [
        delta
        async for delta in _stream_ollama(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
            temperature=0.4,
            top_p=0.9,
            max_tokens=64,
            num_ctx=512,
            timeout=5,
            keep_alive="2h",
        )
    ]
    assert deltas == ["سلام"]


@pytest.mark.asyncio
async def test_stream_ollama_model_not_found(monkeypatch):
    _patch_streaming_client(
        monkeypatch, lambda request: httpx.Response(404, text="model not found")
    )

    with pytest.raises(OllamaModelNotFoundError):
        [
            delta
            async for delta in _stream_ollama(
                host="http://localhost:11434",
                model="nonexistent-model",
                messages=[{"role": "user", "content": "سلام"}],
                temperature=0.4,
                top_p=0.9,
                max_tokens=64,
                num_ctx=512,
                timeout=5,
                keep_alive="2h",
            )
        ]


# ---------------------------------------------------------------- ای‌جنت‌های رفع‌شده


@pytest.mark.asyncio
async def test_iter_ollama_deltas_skips_non_dict_json():
    # یک سطر JSON معتبر ولی غیر از dictionary (مثل آرایه) نباید کل جریان را بشکند
    lines = [
        "[1,2,3]",
        '"رشتهٔ ساده"',
        "42",
        '{"message": {"content": "سلام"}}',
    ]
    deltas = [delta async for delta in iter_ollama_deltas(_as_lines(lines))]
    assert deltas == ["سلام"]


@pytest.mark.asyncio
async def test_iter_openai_sse_deltas_skips_malformed_choices():
    lines = [
        "data: [bad json",
        "data: [1,2]",
        'data: {"choices": "not-a-list"}',
        'data: {"choices": [{"delta": null}]}',
        'data: {"choices": [{"delta": {"content": "درود"}}]}',
    ]
    deltas = [delta async for delta in iter_openai_sse_deltas(_as_lines(lines))]
    assert deltas == ["درود"]


def test_ollama_stats_tolerates_null_fields():
    # اولاما در بعضی حالت‌ها فیلدهای آماری را null برمی‌گرداند؛ قبلاً TypeError می‌داد
    stats = ollama_stats({"total_duration": None, "prompt_eval_count": None, "eval_count": None})
    assert stats == {
        "total_duration_ms": 0,
        "prompt_eval_count": 0,
        "eval_count": 0,
        "tokens_per_sec": 0.0,
    }


def test_ollama_stats_computes_tokens_per_sec():
    stats = ollama_stats({"eval_count": 100, "eval_duration": 2_000_000_000})
    assert stats["tokens_per_sec"] == 50.0


@pytest.mark.asyncio
async def test_chat_generate_with_null_stats_does_not_crash():
    mock_response_data = {
        "message": {"role": "assistant", "content": "پاسخ"},
        "total_duration": None,
        "prompt_eval_count": None,
        "eval_count": None,
    }
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = httpx.Response(200, json=mock_response_data)
        answer, thinking, stats = await chat_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
        )
    assert answer == "پاسخ"
    assert stats["total_duration_ms"] == 0


@pytest.mark.asyncio
async def test_chat_generate_api_malformed_response_raises_llm_error():
    # ساختار غیرمنتظرهٔ پاسخ ابری باید LLMError روشن بدهد
    # (خود chat_generate طبق طراحی به Ollama محلی برمی‌گردد)
    from src.llm import chat_generate_api

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = httpx.Response(200, json={"unexpected": "structure"})
        with pytest.raises(LLMError):
            await chat_generate_api(
                base_url="https://api.example.com/v1",
                api_key="gsk_test",
                model="test-model",
                messages=[{"role": "user", "content": "سلام"}],
            )


@pytest.mark.asyncio
async def test_iter_ollama_deltas_captures_done_chunk_meta():
    lines = [
        '{"message": {"content": "سلام"}}',
        '{"done": true, "eval_count": 42, "eval_duration": 1000000000}',
    ]
    meta: dict = {}
    deltas = [d async for d in iter_ollama_deltas(_as_lines(lines), meta)]
    assert deltas == ["سلام"]
    assert meta == {"eval_count": 42, "eval_duration": 1_000_000_000}


@pytest.mark.asyncio
async def test_iter_openai_sse_deltas_captures_usage():
    lines = [
        'data: {"choices": [{"delta": {"content": "سلام"}}]}',
        'data: {"choices": [], "usage": {"completion_tokens": 7}}',
        "data: [DONE]",
    ]
    meta: dict = {}
    deltas = [d async for d in iter_openai_sse_deltas(_as_lines(lines), meta)]
    assert deltas == ["سلام"]
    assert meta == {"eval_count": 7}


@pytest.mark.asyncio
async def test_iter_ollama_deltas_captures_done_reason_length():
    lines = [
        '{"message": {"content": "نیمهٔ پاسخ"}}',
        '{"done": true, "done_reason": "length", "eval_count": 10}',
    ]
    meta: dict = {}
    deltas = [d async for d in iter_ollama_deltas(_as_lines(lines), meta)]
    assert deltas == ["نیمهٔ پاسخ"]
    assert meta["done_reason"] == "length"


@pytest.mark.asyncio
async def test_stream_generate_continues_when_truncated_by_token_limit(monkeypatch):
    calls: list[list] = []

    async def truncated_once(*args, **kwargs):
        calls.append(list(kwargs.get("messages") or []))
        if kwargs.get("meta") is not None:
            kwargs["meta"]["done_reason"] = "length"
            kwargs["meta"]["eval_count"] = 4
        yield "بخش اول پاسخ که بریده شد"

    async def complete_once(*args, **kwargs):
        calls.append(list(kwargs.get("messages") or []))
        if kwargs.get("meta") is not None:
            kwargs["meta"]["done_reason"] = "stop"
            kwargs["meta"]["eval_count"] = 3
        yield " و ادامهٔ کامل آن."

    rounds = [truncated_once, complete_once]

    async def fake_ollama(*args, **kwargs):
        fn = rounds.pop(0) if rounds else complete_once
        async for d in fn(*args, **kwargs):
            yield d

    monkeypatch.setattr(llm_module, "_stream_ollama", fake_ollama)
    meta: dict = {}
    deltas = [
        d
        async for d in stream_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
            max_tokens=4,
            meta=meta,
        )
    ]
    assert "".join(deltas) == "بخش اول پاسخ که بریده شد و ادامهٔ کامل آن."
    assert meta["done_reason"] == "stop"
    assert meta["eval_count"] == 7
    assert len(calls) == 2
    # دور دوم باید متن بریده را به‌عنوان پیام دستیار داشته باشد، نه از نو شروع کند
    second = calls[1]
    assert any(m.get("role") == "assistant" and "بخش اول" in m.get("content", "") for m in second)


@pytest.mark.asyncio
async def test_stream_generate_stops_continuing_at_max_continuations(monkeypatch):
    call_count = 0

    async def always_truncated(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if kwargs.get("meta") is not None:
            kwargs["meta"]["done_reason"] = "length"
        yield "تکه "

    monkeypatch.setattr(llm_module, "_stream_ollama", always_truncated)
    deltas = [
        d
        async for d in stream_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
            max_tokens=4,
            max_continuations=2,
        )
    ]
    # دور اول + ۲ ادامه = ۳ فراخوانی، نه بی‌نهایت
    assert call_count == 3
    assert len("".join(deltas)) > 0


@pytest.mark.asyncio
async def test_stream_generate_no_continuation_when_finished_naturally(monkeypatch):
    call_count = 0

    async def finished(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if kwargs.get("meta") is not None:
            kwargs["meta"]["done_reason"] = "stop"
        yield "پاسخ کامل"

    monkeypatch.setattr(llm_module, "_stream_ollama", finished)
    deltas = [
        d
        async for d in stream_generate(
            host="http://localhost:11434",
            model="qwen2.5:14b",
            messages=[{"role": "user", "content": "سلام"}],
        )
    ]
    assert call_count == 1
    assert "".join(deltas) == "پاسخ کامل"


def test_to_openai_messages_converts_ollama_style_images():
    from src.llm import _to_openai_messages

    messages = [
        {"role": "system", "content": "پرامپت"},
        {"role": "user", "content": "این چیه؟", "images": ["QUJD"]},
    ]
    converted = _to_openai_messages(messages)
    assert converted[0] == {"role": "system", "content": "پرامپت"}
    assert converted[1]["role"] == "user"
    parts = converted[1]["content"]
    assert parts[0] == {"type": "text", "text": "این چیه؟"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"


def test_to_openai_messages_passes_text_through():
    from src.llm import _to_openai_messages

    messages = [{"role": "user", "content": "سلام"}]
    assert _to_openai_messages(messages) == messages


def test_client_timeout_zero_disables_read_deadline():
    """مقدار ۰ برای LLM_TIMEOUT یعنی پاسخ‌خوانی بدون سقف زمانی."""
    from src.llm import _client_timeout

    assert _client_timeout(0).read is None
    assert _client_timeout(300).read == 300.0


@pytest.mark.asyncio
@pytest.mark.parametrize(("timeout", "expected_read"), [(0, None), (300, 300.0)])
async def test_chat_generate_client_timeout_matches_llm_timeout(
    monkeypatch, timeout, expected_read
):
    """مسیر غیرجریانی هم مثل مسیر جریانی است: ۰ یعنی خواندن پاسخ بدون سقف زمانی."""
    captured: dict = {}
    real_client = httpx.AsyncClient

    def factory(**kwargs):
        captured.update(kwargs)
        return real_client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"message": {"content": "سلام"}})
            ),
            **kwargs,
        )

    monkeypatch.setattr("src.llm.httpx.AsyncClient", factory)
    answer, _thinking, _stats = await chat_generate(
        host="http://localhost:11434",
        model="qwen2.5:14b",
        messages=[{"role": "user", "content": "سلام"}],
        timeout=timeout,
    )
    assert answer == "سلام"
    read_value = captured["timeout"].read
    if expected_read is None:
        assert read_value is None
    else:
        assert read_value == expected_read


def test_api_timeout_zero_leaves_cloud_calls_unbounded():
    """با LLM_TIMEOUT=0 سقف ۶۰ ثانیه‌ای API ابری هم برداشته می‌شود."""
    from src.llm import _api_timeout

    assert _api_timeout(0) is None
    assert _api_timeout(None) is None
    assert _api_timeout(300) == 60.0
    assert _api_timeout(15) == 15.0


def test_default_timeouts_are_unlimited():
    """پیش‌فرض توابع مدل یعنی «بدون سقف زمانی»، نه یک عدد سخت‌کدشده."""
    import inspect

    from src.llm import chat_generate, stream_generate

    assert inspect.signature(chat_generate).parameters["timeout"].default == 0
    assert inspect.signature(stream_generate).parameters["timeout"].default == 0


def test_timeout_message_avoids_zero_seconds():
    """در حالت بدون سقف، پیام خطا نباید «گذشت ۰ ثانیه» بگوید."""
    from src.llm import _timeout_message

    assert "0 ثانیه" not in _timeout_message(0)
    assert "30 ثانیه" in _timeout_message(30)
