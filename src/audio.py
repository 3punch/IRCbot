"""صدا — تبدیل گفتار به متن (STT) و متن به گفتار (TTS)، کاملاً محلی و بدون API.

- STT با ``faster-whisper`` روی CPU؛ مدل در اولین استفاده از Hugging Face دانلود
  و در پوشهٔ کش محلی (``AUDIO_CACHE_DIR``) نگه داشته می‌شود.
- TTS با ``piper-tts`` و صداهای فارسی مخزن ``rhasspy/piper-voices``؛ خروجی
  OGG/Opus است تا به‌صورت ویس تلگرام فرستاده شود.

هر خطا به ``AudioError`` با پیام آمادهٔ نمایش فارسی تبدیل می‌شود.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("bot.audio")

DEFAULT_STT_MODEL = "small"
DEFAULT_TTS_VOICE = "fa_IR-amir-medium"
PIPER_REPO_ID = "rhasspy/piper-voices"
DEFAULT_CACHE_DIR = "~/.cache/ircbot"
# سقف کاراکتر ورودی TTS تا یک درخواست بزرگ CPU را برای دقایق اشغال نکند
MAX_TTS_CHARS = 4096

# مدل‌های بارگذاری‌شده تا هر بار از نو در رم بارگذاری نشوند
_whisper_models: dict[str, Any] = {}
_piper_voices: dict[str, Any] = {}
# بارگذاری هم‌زمان مدل از دو نخ نباید مدل را دو بار در رم بسازد
_whisper_lock = threading.Lock()
_piper_lock = threading.Lock()
# پوشهٔ کش تعیین‌شده از تنظیمات برنامه (اولویت بر متغیر محیطی)
_configured_cache_dir: Path | None = None


class AudioError(Exception):
    """خطای عملیات صوتی با پیام آمادهٔ نمایش به کاربر."""


def configure_cache_dir(path: str | Path | None = None) -> Path | None:
    """تعیین پوشهٔ کش مدل‌های صوتی از تنظیمات برنامه.

    ``None`` یعنی بازگشت به رفتار پیش‌فرض (متغیر محیطی ``AUDIO_CACHE_DIR``).
    مقدار ``.env`` فقط از این مسیر به ماژول صدا می‌رسد؛ پیش‌تر ``os.environ``
    مستقیم خوانده می‌شد و مقدار داخل ``.env`` نادیده می‌ماند.
    """
    global _configured_cache_dir
    if path is None:
        _configured_cache_dir = None
        return None
    resolved = Path(path).expanduser()
    resolved.mkdir(parents=True, exist_ok=True)
    _configured_cache_dir = resolved
    return resolved


def _cache_dir() -> Path:
    """پوشهٔ کش مدل‌های صوتی (اولویت: تنظیمات برنامه، سپس AUDIO_CACHE_DIR)."""
    if _configured_cache_dir is not None:
        _configured_cache_dir.mkdir(parents=True, exist_ok=True)
        return _configured_cache_dir
    raw = os.environ.get("AUDIO_CACHE_DIR") or DEFAULT_CACHE_DIR
    path = Path(raw).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _decode_audio(audio_bytes: bytes) -> Any:
    """رمزگشایی فایل صوتی (ogg، webm، mp3 و…) به آرایهٔ float32 مونو ۱۶ کیلوهرتز."""
    try:
        import av
        import numpy as np
    except ImportError as exc:  # pragma: no cover - وابستگی نصب‌نشده
        raise AudioError("کتابخانه‌های صوتی نصب نیستند؛ requirements.txt را نصب کنید.") from exc

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    samples: list[Any] = []
    try:
        with av.open(io.BytesIO(audio_bytes)) as container:
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    samples.append(resampled.to_ndarray()[0])
            for resampled in resampler.resample(None):
                samples.append(resampled.to_ndarray()[0])
    except Exception as exc:
        raise AudioError("خواندن فایل صوتی ممکن نبود؛ فایل صوتی معتبر بفرستید.") from exc
    if not samples:
        raise AudioError("هیچ گفتاری در فایل پیدا نشد؛ دوباره تلاش کنید.")
    return np.concatenate(samples).astype(np.float32)


def _get_whisper_model(model_name: str) -> Any:
    """بارگذاری (یا خواندن از کش) مدل تبدیل گفتار به متن."""
    cached = _whisper_models.get(model_name)
    if cached is not None:
        return cached
    with _whisper_lock:
        # بررسی دوباره داخل قفل؛ ممکن است نخ دیگری هم‌زمان مدل را بارگذاری کرده باشد
        cached = _whisper_models.get(model_name)
        if cached is not None:
            return cached
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - وابستگی نصب‌نشده
            raise AudioError(
                "کتابخانهٔ تبدیل گفتار به متن نصب نیست؛ requirements.txt را نصب کنید."
            ) from exc
        try:
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                download_root=str(_cache_dir() / "whisper"),
            )
        except Exception as exc:
            raise AudioError(f"بارگذاری مدل تبدیل گفتار ناموفق بود: {exc}") from exc
        _whisper_models[model_name] = model
        return model


def _transcribe_sync(audio_bytes: bytes, language: str, model_name: str) -> str:
    audio = _decode_audio(audio_bytes)
    whisper = _get_whisper_model(model_name or DEFAULT_STT_MODEL)
    try:
        segments, _info = whisper.transcribe(audio, language=language or None)
        text = " ".join(seg.text.strip() for seg in segments).strip()
    except Exception as exc:
        raise AudioError(f"تبدیل گفتار به متن ناموفق بود: {exc}") from exc
    if not text:
        raise AudioError("هیچ گفتاری در فایل پیدا نشد؛ دوباره تلاش کنید.")
    log.info("گفتار به متن تبدیل شد (%d کاراکتر).", len(text))
    return text


async def transcribe_audio(
    *,
    audio_bytes: bytes,
    language: str = "",
    model: str = DEFAULT_STT_MODEL,
) -> str:
    """تبدیل فایل صوتی به متن با مدل محلی Whisper."""
    if not audio_bytes:
        raise AudioError("فایل صوتی خالی است.")
    return await asyncio.to_thread(
        _transcribe_sync, audio_bytes, language, model or DEFAULT_STT_MODEL
    )


def _resolve_voice_path(voice: str) -> tuple[str, str]:
    """مسیر مدل onnx و کانفیگ صدای Piper؛ نام صدا در صورت نبود، از HF دانلود می‌شود."""
    local = Path(voice).expanduser()
    if local.suffix == ".onnx":
        if not local.exists() or not Path(f"{local}.json").exists():
            raise AudioError(f"فایل صدای TTS پیدا نشد: {voice}")
        return str(local), f"{local}.json"

    voice_name = voice.strip() or DEFAULT_TTS_VOICE
    # نام‌گذاری صداهای Piper: fa_IR-amir-medium → fa/fa_IR/amir/medium/fa_IR-amir-medium.onnx
    parts = voice_name.split("-")
    if len(parts) != 3 or "_" not in parts[0]:
        raise AudioError(f"نام صدای TTS نامعتبر است: {voice_name}")
    lang_region, speaker, quality = parts
    lang = lang_region.split("_", 1)[0]
    rel_dir = f"{lang}/{lang_region}/{speaker}/{quality}"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - وابستگی نصب‌نشده
        raise AudioError(
            "کتابخانهٔ دریافت مدل صوتی نصب نیست؛ requirements.txt را نصب کنید."
        ) from exc
    cache_dir = str(_cache_dir() / "piper")
    try:
        model_path = hf_hub_download(
            repo_id=PIPER_REPO_ID,
            filename=f"{rel_dir}/{voice_name}.onnx",
            cache_dir=cache_dir,
        )
        config_path = hf_hub_download(
            repo_id=PIPER_REPO_ID,
            filename=f"{rel_dir}/{voice_name}.onnx.json",
            cache_dir=cache_dir,
        )
    except Exception as exc:
        raise AudioError(f"دریافت مدل صدای محلی ناموفق بود: {exc}") from exc
    return model_path, config_path


def _get_piper_voice(voice: str) -> Any:
    """بارگذاری (یا خواندن از کش) مدل صدای Piper."""
    model_path, config_path = _resolve_voice_path(voice)
    cached = _piper_voices.get(model_path)
    if cached is not None:
        return cached
    with _piper_lock:
        cached = _piper_voices.get(model_path)
        if cached is not None:
            return cached
        try:
            from piper_tts import PiperVoice
        except ImportError as exc:  # pragma: no cover - وابستگی نصب‌نشده
            raise AudioError("کتابخانهٔ ساخت گفتار نصب نیست؛ requirements.txt را نصب کنید.") from exc
        try:
            loaded = PiperVoice.load(model_path, config_path=config_path)
        except Exception as exc:
            raise AudioError(f"بارگذاری مدل گفتار ناموفق بود: {exc}") from exc
        _piper_voices[model_path] = loaded
        return loaded


def _encode_ogg_opus(chunks: list[Any]) -> bytes:
    """تبدیل تکه‌های صوتی Piper (PCM 16 بیتی) به OGG/Opus برای ویس تلگرام."""
    try:
        import av
    except ImportError as exc:  # pragma: no cover - وابستگی نصب‌نشده
        raise AudioError("کتابخانهٔ صوتی نصب نیست؛ requirements.txt را نصب کنید.") from exc

    out = io.BytesIO()
    container: Any = None
    try:
        container = av.open(out, mode="w", format="ogg")
        stream = container.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        stream.bit_rate = 32000
        resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
        for chunk in chunks:
            frame = av.AudioFrame(format="s16", layout="mono", samples=len(chunk.audio_int16_array))
            frame.sample_rate = chunk.sample_rate
            frame.planes[0].update(chunk.audio_int16_bytes)
            for resampled in resampler.resample(frame):
                for packet in stream.encode(resampled):
                    container.mux(packet)
        for resampled in resampler.resample(None):
            for packet in stream.encode(resampled):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
        container.close()
        container = None
    except AudioError:
        raise
    except Exception as exc:
        raise AudioError(f"تبدیل گفتار به ویس تلگرام ناموفق بود: {exc}") from exc
    finally:
        # در صورت خطا، container باز نماند و منابع آزاد شوند
        if container is not None:
            with contextlib.suppress(Exception):
                container.close()
    return out.getvalue()


def _synthesize_sync(text: str, voice: str) -> bytes:
    piper_voice = _get_piper_voice(voice)
    try:
        chunks = list(piper_voice.synthesize(text))
    except Exception as exc:
        raise AudioError(f"ساخت گفتار ناموفق بود: {exc}") from exc
    if not chunks:
        raise AudioError("ساخت گفتار خالی بود.")
    data = _encode_ogg_opus(chunks)
    if not data:
        raise AudioError("ساخت گفتار خالی بود.")
    log.info("گفتار ساخته شد (%d بایت).", len(data))
    return data


async def synthesize_speech(*, text: str, voice: str = DEFAULT_TTS_VOICE) -> bytes:
    """ساخت ویس OGG/Opus از متن با مدل محلی Piper."""
    text = text.strip()
    if not text:
        raise AudioError("متنی برای گفتار داده نشد.")
    if len(text) > MAX_TTS_CHARS:
        raise AudioError(f"متن برای گفتار نباید بیش از {MAX_TTS_CHARS} کاراکتر باشد.")
    return await asyncio.to_thread(_synthesize_sync, text, voice or DEFAULT_TTS_VOICE)
