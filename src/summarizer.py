"""خلاصه‌سازی خودکار گفتگو — فشرده‌سازی تاریخچهٔ بلند به‌جای بریدنِ کور.

وقتی تعداد پیام‌ها از آستانه بگذرد، قدیمی‌ترین پیام‌ها (به‌جز چند نوبت آخر)
به یک خلاصهٔ فشرده تبدیل و در پرامپت سیستمی تزریق می‌شوند. این کار اجازه می‌دهد
زمینهٔ بلندمدت حفظ شود، حتی اگر پنجرهٔ کانتکست محدود باشد.

دو مسیر خلاصه:
- ``llm_summarize``: یک فراخوانی اختیاری (معمولاً مدل زبانی) برای خلاصهٔ باهوش.
- ``extractive_summarize``: پشتیبانِ قطعی و بدون مدل؛ جملات کلیدی را برمی‌گزیند.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable

from src.memory import MemoryManager

log = logging.getLogger("bot.summarizer")

# نوع امضای فراخوانِ خلاصهٔ LLM: متنِ گفتگو را می‌گیرد و خلاصه برمی‌گرداند
SummarizeFn = Callable[[str], Awaitable[str]]

# سقف پیش‌فرض طول خلاصه (کاراکتر)
DEFAULT_MAX_SUMMARY_CHARS = 1200


def _build_transcript(messages: list) -> str:
    """تبدیل پیام‌ها به متنِ «نقش: محتوا» برای خوردن توسط مدل/خلاصه‌ساز."""
    lines = []
    for m in messages:
        role = getattr(m, "role", "?")
        content = getattr(m, "content", "")
        who = "کاربر" if role == "user" else ("دستیار" if role == "assistant" else role)
        lines.append(f"{who}: {content.strip()}")
    return "\n".join(lines)


def extractive_summarize(transcript: str, max_chars: int = DEFAULT_MAX_SUMMARY_CHARS) -> str:
    """خلاصهٔ استخراجیِ بدون مدل: گزینش جملات کلیدیِ ابتدای هر نوبت.

    رویکرد ساده و قطعی: برای هر نوبت، جملهٔ اولِ کاربر و جمع‌بندیِ کوتاهِ
    دستیار را نگه می‌داریم و در صورت لزوم از انتها کوتاه می‌کنیم. این پشتیبانِ
    مطمئنی است وقتی مدلِ خلاصه‌ساز در دسترس نیست.
    """
    turns: list[str] = []
    current_who = None
    buffer: list[str] = []

    def flush() -> None:
        if current_who and buffer:
            text = " ".join(buffer).strip()
            if text:
                # فقط جملهٔ اول/دوِ اول از هر نوبت برای ایجاز
                sentences = re.split(r"(?<=[.!؟؟])\s+", text)
                head = " ".join(sentences[:2]).strip()
                turns.append(f"{current_who}: {head or text[:160]}")

    for line in transcript.splitlines():
        if ":" in line:
            who, _, rest = line.partition(":")
            if who in ("کاربر", "دستیار") and rest.strip():
                flush()
                current_who = who
                buffer = [rest.strip()]
                continue
        if current_who:
            buffer.append(line.strip())
    flush()

    summary = "\n".join(turns)
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0] + "…"
    return summary


async def llm_summarize_with(
    transcript: str,
    *,
    host: str,
    model: str,
    api_key: str = "",
    api_base_url: str = "",
    api_model: str = "",
    timeout: float | None = 0,
) -> str:
    """خلاصه‌سازی با مدل زبانی (اول API ابری، بعد Ollama) از طریق chat_generate."""
    from src.llm import chat_generate

    prompt = (
        "متن زیر بخشی از گفتگوی یک دستیار هوش مصنوعی است. آن را به فارسیِ روان و "
        "فشرده خلاصه کن، به‌گونه‌ای که نکات کلیدی، تصمیم‌ها و موضوعات اصلی حفظ شوند. "
        "فقط خلاصه را بنویس، بدون مقدمه.\n\n---\n" + transcript
    )
    answer, _, _ = await chat_generate(
        host=host,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=512,
        timeout=timeout,
        api_key=api_key,
        api_base_url=api_base_url,
        api_model=api_model,
    )
    return answer.strip()


async def summarize_conversation(
    memory: MemoryManager,
    chat_id: int,
    *,
    threshold: int = 16,
    keep_recent: int = 6,
    llm_summarize: SummarizeFn | None = None,
    max_chars: int = DEFAULT_MAX_SUMMARY_CHARS,
) -> str | None:
    """در صورت لازم بودن، تاریخچهٔ قدیمی را خلاصه و ذخیره کن.

    خروجی: متن خلاصهٔ جدید، یا ``None`` اگر نیازی به خلاصه‌سازی نبود.
    اگر ``llm_summarize`` داده شود و خطا دهد، به خلاصهٔ استخراجی برمی‌گردیم.
    """
    stats = memory.get_stats(chat_id)
    if stats.get("messages_count", 0) < threshold:
        return None

    condensable = memory.get_condensable_messages(chat_id, keep_recent)
    if not condensable:
        return None

    transcript = _build_transcript(condensable)
    summary_body = ""
    if llm_summarize is not None:
        try:
            summary_body = (await llm_summarize(transcript))[:max_chars]
        except Exception as exc:  # noqa: BLE001 - هر خطای مدل → پشتیبان استخراجی
            log.warning("خلاصه‌سازی LLM ناموفق (%s)؛ استفاده از پشتیبان استخراجی.", exc)
            summary_body = ""
    if not summary_body:
        summary_body = extractive_summarize(transcript, max_chars)

    previous = memory.get_summary(chat_id)
    merged = f"{previous}\n{summary_body}".strip() if previous else summary_body
    # جلوگیری از تورم بی‌حد خلاصه
    if len(merged) > max_chars * 2:
        merged = merged[-max_chars * 2 :]
    memory.set_summary(chat_id, merged)
    log.info(
        "چت %s خلاصه شد: %d پیام قدیمی → %d کاراکتر خلاصه.",
        chat_id,
        len(condensable),
        len(merged),
    )
    return merged
