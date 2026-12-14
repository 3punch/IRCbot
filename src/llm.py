"""
کلاینت ارتباط با موتور هوش مصنوعی محلی Ollama.
پشتیبانی از مدل‌های پیشرفته (مانند Qwen 2.5، DeepSeek-R1 و Llama 3.3)،
تفکیک بخش تفکر استدلالی (<think>) و مدیریت خطاهای محلی.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

log = logging.getLogger("bot.llm")

# الگوی شناسایی بخش‌های تفکر در مدل‌های استدلالی مانند DeepSeek-R1
THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class LLMError(Exception):
    """خطای پایه ارتباط با مدل."""


class OllamaConnectionError(LLMError):
    """خطای عدم اتصال به سرویس Ollama."""


class OllamaModelNotFoundError(LLMError):
    """خطای موجود نبودن مدل در مخزن محلی Ollama."""


class OllamaTimeoutError(LLMError):
    """خطای پایان مهلت پاسخگویی مدل."""


def _client_timeout(timeout: float | None, connect: float = 10.0) -> httpx.Timeout:
    """مهلت‌های HTTP؛ مقدار صفر یا منفی یعنی خواندن پاسخ بدون سقف زمانی."""
    read = float(timeout) if timeout and timeout > 0 else None
    return httpx.Timeout(connect=connect, read=read, write=10.0, pool=10.0)


def _api_timeout(timeout: float | None) -> float | None:
    """مهلت خواندن API ابری؛ ۰ یا None یعنی بدون سقف، وگرنه حداکثر ۶۰ ثانیه."""
    if not timeout or timeout <= 0:
        return None
    return min(float(timeout), 60.0)


def _timeout_message(timeout: float | None) -> str:
    """متن خطای پایان مهلت مدل؛ در حالت بدون سقف، عدد ثانیه بی‌معناست."""
    if timeout and timeout > 0:
        return (
            f"مدل پس از گذشت {int(timeout)} ثانیه پاسخ نداد. "
            "ممکن است مدل برای منابع سخت‌افزاری سنگین باشد."
        )
    return "مهلت اتصال یا ارسال درخواست به مدل به پایان رسید؛ دوباره تلاش کنید."


def extract_thinking(raw_text: str) -> tuple[str | None, str]:
    """
    تفکیک بخش فکر کردن مدل (<think>...</think>) از پاسخ نهایی.
    خروجی: (متن تفکر یا None، پاسخ نهایی تمیز شده)
    """
    if not raw_text:
        return None, ""

    matches = THINK_PATTERN.findall(raw_text)
    if matches:
        # مدل امکان دارد چند بلوک تفکر جداگانه تولید کند؛ همه باید حفظ شوند
        thinking = "\n\n".join(part.strip() for part in matches if part.strip())
        answer = THINK_PATTERN.sub("", raw_text).strip()
        return (thinking if thinking else None), answer

    # بررسی تگ‌های باز بدون بسته شدن (در صورت قطع شدن توکن)
    if "<think>" in raw_text and "</think>" not in raw_text:
        parts = raw_text.split("<think>", 1)
        return parts[1].strip(), parts[0].strip()

    return None, raw_text.strip()


# تگ‌های تفکر؛ chr استفاده شد تا در جریان پردازش متن، تگ HTML تلقی نشود
_OPEN_THINK_TAG = chr(60) + "think" + chr(62)
_CLOSE_THINK_TAG = chr(60) + "/think" + chr(62)

# حداکثر دفعات ادامه‌دادن پاسخ بریده‌شده با سقف توکن؛ هر بار سقف دوبرابر می‌شود
# (با سفت‌بستنِ سقفِ ادامه، پاسخ عملاً می‌تواند تا چند برابر سقف اولیه کامل شود)
MAX_STREAM_CONTINUATIONS = 3


def _is_truncated_meta(meta: dict[str, Any] | None) -> bool:
    """آیا جریان با سقف توکن بریده شده است (نه تمام‌شدهٔ طبیعی)؟"""
    if not meta:
        return False
    reason = meta.get("done_reason")
    return isinstance(reason, str) and reason.lower() == "length"


def strip_thinking_partial(raw_text: str) -> str:
    """
    متنی که در حین تولید تدریجی پاسخ قابل نمایش است.

    همان منطق extract_thinking را به کار می‌برد: بلوک تفکر کامل حذف می‌شود و اگر
    مدل هنوز داخل بلوک تفکر باشد، بخش ناتمام نمایش داده نمی‌شود.
    """
    return extract_thinking(raw_text)[1].replace(_CLOSE_THINK_TAG, "")


async def iter_ollama_deltas(
    lines: AsyncIterator[str], meta: dict[str, Any] | None = None
) -> AsyncIterator[str]:
    """استخراج تکه‌های متن از جریان NDJSON پاسخ اولاما.

    اگر ``meta`` داده شود، آمار نهایی تکهٔ ``done`` (شمار توکن‌های تولیدشده و
    مدت زمان ارزیابی) در آن ذخیره می‌شود تا بتوان سرعت تولید را نشان داد.
    """
    # آیا بلوک تفکر باز است؟ تا تگ بسته فقط یک بار و پیش از نخستین متن پاسخ بیاید
    thinking_open = False
    async for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            log.debug("خط NDJSON نامعتبر در جریان اولاما نادیده گرفته شد.")
            continue
        # یک سطر JSON معتبر ولی غیر از dictionary (مثلاً آرایه) نباید کل جریان را بشکند
        if not isinstance(data, dict):
            log.debug("NDJSON غیرمنتظره در جریان اولاما نادیده گرفته شد.")
            continue
        if data.get("error"):
            raise LLMError(str(data["error"]))
        message = data.get("message")
        if isinstance(message, dict):
            # مدل‌های استدلالی (مانند Qwen3 و Gemma 4) ابتدا بخش تفکر را در فیلد
            # «thinking» می‌فرستند و تنها بعد از آن متن پاسخ را. اگر این تکه‌ها
            # نادیده گرفته شوند، نگهبان سکوتِ جریان آن‌ها را «بی‌خروجی» می‌بیند و
            # پاسخ را نیمه‌کاره قطع می‌کند؛ پس به شکل بلوک <think> تحویل می‌شوند.
            thinking = message.get("thinking") or ""
            if thinking:
                if not thinking_open:
                    yield _OPEN_THINK_TAG
                    thinking_open = True
                yield thinking
            delta = message.get("content") or ""
            if delta:
                if thinking_open:
                    yield _CLOSE_THINK_TAG
                    thinking_open = False
                yield delta
        if data.get("done"):
            # تفکری که متن پاسخ نداشت هم باید بسته شود تا پاسخ نهایی خالی نماند
            if thinking_open:
                yield _CLOSE_THINK_TAG
                thinking_open = False
            if meta is not None:
                # دلیل پایان تولید: stop یعنی مدل خودش تمام کرد، length یعنی به
                # سقف توکن (num_predict) خورد و وسط جمله برید؛ برای ادامه‌دادن لازم است
                done_reason = data.get("done_reason")
                if isinstance(done_reason, str) and done_reason:
                    meta["done_reason"] = done_reason
                eval_count = data.get("eval_count")
                eval_duration = data.get("eval_duration")
                if isinstance(eval_count, int):
                    meta["eval_count"] = eval_count
                if isinstance(eval_duration, int) and eval_duration > 0:
                    meta["eval_duration"] = eval_duration


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """تبدیل پیام‌های سبک اولاما (کلید ``images``) به قالب vision استاندارد OpenAI."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        images = message.get("images")
        content = message.get("content", "")
        if isinstance(images, list) and images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
            for image in images:
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                    }
                )
            converted.append({"role": message["role"], "content": parts})
        else:
            converted.append({"role": message["role"], "content": content})
    return converted


async def iter_openai_sse_deltas(
    lines: AsyncIterator[str], meta: dict[str, Any] | None = None
) -> AsyncIterator[str]:
    """استخراج تکه‌های متن از جریان SSE سازگار با OpenAI (مانند Groq و OpenRouter).

    اگر ``meta`` داده شود، ``usage.completion_tokens`` تکهٔ پایانی جریان در آن
    ذخیره می‌شود (وقتی درخواست ``stream_options.include_usage`` داشته باشد).
    """
    thinking_open = False
    async for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if not payload:
            continue
        if payload == "[DONE]":
            # پایان رسمی جریان SSE؛ هر خط بعدی نادیده گرفته می‌شود
            return
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            log.debug("خط SSE نامعتبر در جریان API نادیده گرفته شد.")
            continue
        # ساختار غیرمنتظره (مثلاً JSON غیر از dictionary) جریان را متوقف نمی‌کند
        if not isinstance(data, dict):
            continue
        usage = data.get("usage")
        if meta is not None and isinstance(usage, dict):
            completion_tokens = usage.get("completion_tokens")
            if isinstance(completion_tokens, int):
                meta["eval_count"] = completion_tokens
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        # دلیل پایان تولید در API ابری: stop = تمام‌شده، length = بریده‌شده با سقف توکن
        if meta is not None:
            finish_reason = choices[0].get("finish_reason")
            if isinstance(finish_reason, str) and finish_reason:
                meta["done_reason"] = finish_reason
        delta_obj = choices[0].get("delta")
        if not isinstance(delta_obj, dict):
            continue
        # مدل‌های استدلالی ابری، تفکر را در فیلد جداگانه می‌فرستند؛ همان بلوک
        # <think> ساخته می‌شود تا نگهبان سکوتِ جریان، پاسخ را قطع نکند
        reasoning = delta_obj.get("reasoning_content") or delta_obj.get("reasoning") or ""
        if reasoning:
            if not thinking_open:
                yield _OPEN_THINK_TAG
                thinking_open = True
            yield reasoning
        delta = delta_obj.get("content") or ""
        if delta:
            if thinking_open:
                yield _CLOSE_THINK_TAG
                thinking_open = False
            yield delta


async def _stream_chat(
    url: str,
    payload: dict[str, Any],
    parser: Callable[[AsyncIterator[str], dict[str, Any] | None], AsyncIterator[str]],
    *,
    timeout: float | None,
    headers: dict[str, str] | None = None,
    missing_model: str = "",
    meta: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """درخواست جریانی به endpoint و تحویل تکه‌های متن با پارسر مربوطه."""
    async with httpx.AsyncClient(timeout=_client_timeout(timeout)) as client:
        async with client.stream("POST", url, json=payload, headers=headers) as res:
            if res.status_code == 404 and missing_model:
                await res.aread()
                raise OllamaModelNotFoundError(missing_model)
            if res.status_code != 200:
                body = (await res.aread()).decode("utf-8", errors="replace")
                raise LLMError(f"پاسخ ناموفق (کد {res.status_code}): {body}")
            async for delta in parser(res.aiter_lines(), meta):
                yield delta


async def _stream_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    timeout: float | None,
    meta: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """جریان پاسخ از API ابری سازگار با OpenAI."""
    payload = {
        "model": model,
        # پیام‌هایدارِ تصویر به قالب vision استاندارد OpenAI تبدیل می‌شوند
        "messages": _to_openai_messages(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        # می‌خواهیم تکهٔ پایانی جریان شامل usage (شمار توکن‌ها) باشد
        "stream_options": {"include_usage": True},
    }
    async for delta in _stream_chat(
        f"{base_url.rstrip('/')}/chat/completions",
        payload,
        iter_openai_sse_deltas,
        timeout=timeout,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        meta=meta,
    ):
        yield delta


async def _stream_ollama(
    host: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    num_ctx: int,
    timeout: float | None,
    keep_alive: str,
    meta: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """جریان پاسخ از سرویس محلی اولاما."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
            "repeat_penalty": 1.1,
        },
    }

    try:
        async for delta in _stream_chat(
            f"{host}/api/chat",
            payload,
            iter_ollama_deltas,
            timeout=timeout,
            missing_model=(
                f"مدل '{model}' در اولاما یافت نشد. لطفاً دستور `ollama pull {model}` را اجرا کنید."
            ),
            meta=meta,
        ):
            yield delta

    except httpx.ConnectError as exc:
        log.error("اتصال به سرویس اولاما در %s برقرار نشد: %s", host, exc)
        raise OllamaConnectionError(
            f"عدم امکان اتصال به سرویس Ollama در آدرس {host}.\n"
            "لطفاً مطمئن شوید دستور `ollama serve` اجرا شده است."
        ) from exc

    except httpx.TimeoutException as exc:
        log.error("مهلت پاسخگویی جریانی مدل به پایان رسید (%s ثانیه).", timeout)
        raise OllamaTimeoutError(_timeout_message(timeout)) from exc

    except LLMError:
        raise

    except Exception as exc:
        log.exception("خطای ناشناخته در جریان پاسخ اولاما: %s", exc)
        raise LLMError(f"خطا در پردازش مدل: {exc}") from exc


async def stream_generate(
    host: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.4,
    top_p: float = 0.9,
    max_tokens: int = 2048,
    num_ctx: int = 8192,
    timeout: float = 0,
    keep_alive: str = "2h",
    api_key: str = "",
    api_base_url: str = "",
    api_model: str = "",
    meta: dict[str, Any] | None = None,
    max_continuations: int | None = None,
) -> AsyncIterator[str]:
    target_api_model = api_model or "llama-3.3-70b-versatile"
    target_base_url = api_base_url or "https://api.groq.com/openai/v1"
    use_api = bool(api_key)
    if use_api:
        log.info("درخواست جریانی به API ابری پرسرعت (%s)...", target_api_model)

    received: list[str] = []
    current_messages = list(messages)
    current_max = max_tokens
    if max_continuations is None:
        continuations_left = MAX_STREAM_CONTINUATIONS
    else:
        continuations_left = max(0, min(int(max_continuations), 10))
    total_eval: int | None = None
    started_any = False

    while True:
        round_meta: dict[str, Any] = {}
        round_deltas: list[str] = []
        try:
            if use_api:
                async for delta in _stream_api(
                    base_url=target_base_url,
                    api_key=api_key,
                    model=target_api_model,
                    messages=current_messages,
                    temperature=temperature,
                    max_tokens=current_max,
                    timeout=_api_timeout(timeout),
                    meta=round_meta,
                ):
                    started_any = True
                    round_deltas.append(delta)
                    yield delta
            else:
                async for delta in _stream_ollama(
                    host=host,
                    model=model,
                    messages=current_messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=current_max,
                    num_ctx=num_ctx,
                    timeout=timeout,
                    keep_alive=keep_alive,
                    meta=round_meta,
                ):
                    started_any = True
                    round_deltas.append(delta)
                    yield delta
        except Exception as exc:
            # انتقال به Ollama فقط وقتی مجاز است که هنوز هیچ تکه‌ای تحویل داده نشده باشد
            if use_api and not started_any:
                log.warning(
                    "فراخوانی جریانی API ابری ناموفق بود (%s)؛ انتقال به Ollama محلی...", exc
                )
                use_api = False
                continue
            raise

        round_text = "".join(round_deltas)
        received.append(round_text)
        if meta is not None:
            round_eval = round_meta.get("eval_count")
            if isinstance(round_eval, int) and round_eval > 0:
                total_eval = round_eval if total_eval is None else total_eval + round_eval
                meta["eval_count"] = total_eval
            round_dur = round_meta.get("eval_duration")
            if isinstance(round_dur, int) and round_dur > 0:
                prev_dur = meta.get("eval_duration")
                meta["eval_duration"] = (
                    round_dur if not isinstance(prev_dur, int) else prev_dur + round_dur
                )
            reason = round_meta.get("done_reason")
            if isinstance(reason, str) and reason:
                meta["done_reason"] = reason
            for key in ("prompt_eval_count", "total_duration", "load_duration"):
                if isinstance(round_meta.get(key), int):
                    meta[key] = round_meta[key]
        if not round_deltas or not round_text.strip():
            break
        if not _is_truncated_meta(round_meta) or continuations_left <= 0:
            break
        continuations_left -= 1
        current_max = min(current_max * 2, 32768)
        partial_raw = "".join(received)
        cont_messages = list(messages)
        cont_messages.append({"role": "assistant", "content": partial_raw})
        cont_messages.append(
            {
                "role": "user",
                "content": (
                    "پاسخ قبلی به خاطر رسیدن به سقف طول ناقص ماند و وسط جمله قطع شد. "
                    "بدون تکرار هیچ بخشی از ابتدا، دقیقاً از همان نقطه ادامه بده و پاسخ را کامل کن."
                ),
            }
        )
        current_messages = cont_messages
        log.info(
            "پاسخ بریده شد (length)؛ ادامه‌دادن — سقف توکن دور بعد: %d، ادامه‌های باقی‌مانده: %d",
            current_max,
            continuations_left,
        )


async def check_ollama_health(host: str, timeout: float = 5.0) -> bool:
    """بررسی وضعیت فعال بودن سرویس Ollama."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            res = await client.get(f"{host}/api/tags")
            return res.status_code == 200
    except Exception:
        return False


async def get_available_models(host: str, timeout: float = 10.0) -> list[str]:
    """دریافت لیست نام مدل‌های دانلود شده در Ollama."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            res = await client.get(f"{host}/api/tags")
            if res.status_code != 200:
                return []
            data = res.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return sorted(models)
    except Exception as exc:
        log.warning("خطا در دریافت لیست مدل‌های اولاما: %s", exc)
        return []


def _int_or_zero(value: Any) -> int:
    """مقدار را به int تبدیل می‌کند؛ اولاما گاهی فیلدهای آماری را null برمی‌گرداند."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def ollama_stats(result_data: dict[str, Any]) -> dict[str, Any]:
    """استخراج آمار زمان/توکن از پاسخ اولاما، با تحمل فیلدهای غایب یا null."""
    eval_count = _int_or_zero(result_data.get("eval_count"))
    eval_duration = _int_or_zero(result_data.get("eval_duration"))
    stats: dict[str, Any] = {
        "total_duration_ms": _int_or_zero(result_data.get("total_duration")) // 1_000_000,
        "prompt_eval_count": _int_or_zero(result_data.get("prompt_eval_count")),
        "eval_count": eval_count,
        "tokens_per_sec": (
            round(eval_count / (eval_duration / 1_000_000_000), 1) if eval_duration > 0 else 0.0
        ),
    }
    return stats


async def chat_generate_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.4,
    max_tokens: int = 2048,
    timeout: float | None = 0,
) -> tuple[str, str | None, dict[str, Any]]:
    """ارسال ناهمگام به APIهای پرسرعت ابری (مانند Groq یا OpenRouter برای سرعت زیر ثانیه)."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": _to_openai_messages(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    async with httpx.AsyncClient(timeout=_client_timeout(timeout)) as client:
        res = await client.post(url, json=payload, headers=headers)
        if res.status_code != 200:
            raise LLMError(f"خطا در فراخوانی API ابری (کد {res.status_code}): {res.text}")
        data = res.json()
        # ساختار پاسخ باید دقیقاً طبق قرارداد OpenAI باشد؛ در غیر این صورت پیام روشن می‌دهیم
        try:
            raw_content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"پاسخ API ابری ساختار نامعتبر دارد: {exc}") from exc
        thinking, final_answer = extract_thinking(raw_content)
        return final_answer, thinking, {"source": "api", "model": model}


async def chat_generate(
    host: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.4,
    top_p: float = 0.9,
    max_tokens: int = 2048,
    num_ctx: int = 8192,
    timeout: float | None = 0,
    keep_alive: str = "2h",
    api_key: str = "",
    api_base_url: str = "",
    api_model: str = "",
) -> tuple[str, str | None, dict[str, Any]]:
    """
    ارسال پیام‌ها به مدل و دریافت پاسخ به صورت ناهمگام (Async).
    در صورت تنظیم API_KEY، ابتدا از API فوق سریع استفاده می‌شود و در صورت خطا به اولاما منتقل می‌شود.
    """
    if api_key:
        try:
            target_api_model = api_model or "llama-3.3-70b-versatile"
            target_base_url = api_base_url or "https://api.groq.com/openai/v1"
            log.info("ارسال درخواست به API ابری پرسرعت (%s)...", target_api_model)
            return await chat_generate_api(
                base_url=target_base_url,
                api_key=api_key,
                model=target_api_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=_api_timeout(timeout),
            )
        except Exception as exc:
            log.warning("فراخوانی API ابری ناموفق بود (%s)؛ انتقال به Ollama محلی...", exc)

    url = f"{host}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
            "repeat_penalty": 1.1,
        },
    }

    try:
        # تنظیم timeout برای خواندن پاسخ؛ مقدار ۰ یعنی خواندن بدون سقف زمانی
        client_timeout = _client_timeout(timeout)

        async with httpx.AsyncClient(timeout=client_timeout) as client:
            log.info("ارسال درخواست به مدل %s (تعداد پیام‌ها: %d)", model, len(messages))
            res = await client.post(url, json=payload)

            if res.status_code == 404:
                raise OllamaModelNotFoundError(
                    f"مدل '{model}' در اولاما یافت نشد. لطفاً دستور `ollama pull {model}` را اجرا کنید."
                )

            if res.status_code != 200:
                raise LLMError(f"پاسخ ناموفق از اولاما (کد {res.status_code}): {res.text}")

            result_data = res.json()
            if not isinstance(result_data, dict):
                raise LLMError("پاسخ اولاما dictionary معتبر نیست.")
            message_obj = result_data.get("message") or {}
            raw_content = message_obj.get("content") or ""

            thinking, final_answer = extract_thinking(raw_content)

            stats = ollama_stats(result_data)

            return final_answer, thinking, stats

    except httpx.ConnectError as exc:
        log.error("اتصال به سرویس اولاما در %s برقرار نشد: %s", host, exc)
        raise OllamaConnectionError(
            f"عدم امکان اتصال به سرویس Ollama در آدرس {host}.\n"
            "لطفاً مطمئن شوید دستور `ollama serve` اجرا شده است."
        ) from exc

    except httpx.TimeoutException as exc:
        log.error("مهلت پاسخگویی مدل به پایان رسید (%s ثانیه).", timeout)
        raise OllamaTimeoutError(_timeout_message(timeout)) from exc

    except LLMError:
        raise

    except Exception as exc:
        log.exception("خطای ناشناخته در ارتباط با اولاما: %s", exc)
        raise LLMError(f"خطا در پردازش مدل: {exc}") from exc
