"""صدا — تبدیل گفتار به متن (STT) و متن به گفتار (TTS).

از APIهای سازگار با OpenAI استفاده می‌کند (مثل خود OpenAI یا سرورهای محلی
سازگار با آن). برای STT endpoint ``/audio/transcriptions`` و برای TTS endpoint
``/audio/speech``. توجه: برخی سرویس‌دهنده‌ها مثل Groq این مسیرها را پشتیبانی نمی‌کنند؛
برای صوت باید ``API_BASE_URL`` به سرویسِ پشتیبانی‌کننده اشاره کند.

بدون ``API_KEY`` یا در صورت خطای سرویس، خطای ``AudioError`` با پیامِ
راهنمای فارسی بالا می‌آید تا ربات بتواند مؤدانه پاسخ بدهد.
"""

from __future__ import annotations

import logging

import httpx

log = logging.getLogger("bot.audio")

# نام مدل‌های پیش‌فرض (قابل تنظیم با متغیرهای محیطی)
DEFAULT_STT_MODEL = "whisper-1"
DEFAULT_TTS_MODEL = "tts-1"
DEFAULT_TTS_VOICE = "alloy"


class AudioError(Exception):
    """خطای عملیات صوتی با پیام آمادهٔ نمایش به کاربر."""


def _normalize_base(api_base_url: str) -> str:
    """حذف اسلش انتهایی برای الحاق امن مسیر."""
    return (api_base_url or "").rstrip("/")


def _audio_timeout(timeout: float | None) -> httpx.Timeout:
    """مهلت سرویس صوتی؛ ۰ یا None یعنی خواندن پاسخ بدون سقف زمانی.

    اتصال و ارسال درخواست محدود می‌مانند تا آپلودِ معلق گفتگو را قفل نکند.
    """
    read = float(timeout) if timeout and timeout > 0 else None
    return httpx.Timeout(connect=60.0, read=read, write=60.0, pool=60.0)


async def transcribe_audio(
    *,
    api_key: str,
    api_base_url: str = "",
    audio_bytes: bytes,
    filename: str = "voice.ogg",
    language: str = "",
    model: str = DEFAULT_STT_MODEL,
    timeout: float | None = 0,
) -> str:
    """ارسال فایل صوتی به سرویس transcription و بازگرداندن متن پیاده‌سازی‌شده."""
    if not api_key:
        raise AudioError(
            "برای تبدیل گفتار به متن، API_KEY تنظیم نشده است. "
            "یک API کلیدِ سازگار با OpenAI در .env بگذارید."
        )
    base = _normalize_base(api_base_url) or "https://api.openai.com/v1"
    data = {"model": model}
    if language:
        data["language"] = language
    try:
        async with httpx.AsyncClient(timeout=_audio_timeout(timeout)) as client:
            response = await client.post(
                f"{base}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": (filename, audio_bytes)},
                data=data,
            )
    except httpx.HTTPError as exc:
        raise AudioError(f"ارتباط با سرویس تبدیل گفتار ناموفق بود: {exc}") from exc
    if response.status_code != 200:
        raise AudioError(f"سرویس تبدیل گفتار خطا داد (کد {response.status_code}).")
    try:
        text = (response.json().get("text") or "").strip()
    except Exception as exc:
        raise AudioError("پاسخ سرویس تبدیل گفتار قابل پردازش نیست.") from exc
    if not text:
        raise AudioError("هیچ گفتاری در فایل پیدا نشد؛ دوباره تلاش کنید.")
    log.info("گفتار به متن تبدیل شد (%d کاراکتر).", len(text))
    return text


async def synthesize_speech(
    *,
    api_key: str,
    api_base_url: str = "",
    text: str,
    voice: str = DEFAULT_TTS_VOICE,
    model: str = DEFAULT_TTS_MODEL,
    timeout: float | None = 0,
) -> bytes:
    """ساخت فایل صوتی MP3 از متن با سرویس speech."""
    if not api_key:
        raise AudioError(
            "برای ساخت گفتار (TTS)، API_KEY تنظیم نشده است. "
            "یک API کلیدِ سازگار با OpenAI در .env بگذارید."
        )
    text = text.strip()
    if not text:
        raise AudioError("متنی برای گفتار داده نشد.")
    base = _normalize_base(api_base_url) or "https://api.openai.com/v1"
    try:
        async with httpx.AsyncClient(timeout=_audio_timeout(timeout)) as client:
            response = await client.post(
                f"{base}/audio/speech",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "input": text, "voice": voice},
            )
    except httpx.HTTPError as exc:
        raise AudioError(f"ارتباط با سرویس ساخت گفتار ناموفق بود: {exc}") from exc
    if response.status_code != 200:
        raise AudioError(f"سرویس ساخت گفتار خطا داد (کد {response.status_code}).")
    audio = response.content
    if not audio:
        raise AudioError("سرویس گفتار خالی برگرداند.")
    log.info("گفتار ساخته شد (%d بایت).", len(audio))
    return audio
