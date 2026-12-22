"""
تنظیمات ربات و ماژول LLM با استفاده از Pydantic.
تمام متغیرها را می‌توان از طریق فایل .env یا متغیرهای محیطی سیستم تغییر داد.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """تنظیمات کلی برنامه."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=(),
    )

    # توکن ربات تلگرام
    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")

    # آدرس سرویس Ollama
    ollama_host: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_HOST")

    # مدل پیش‌فرض Ollama: Gemma 4 12B «heretic» بدون سانسور (حدود ۷٫۴ گیگابایت، کانتکست ۱۲۸K)
    model_name: str = Field(
        default="hf.co/igorls/gemma-4-12B-it-heretic-GGUF:Q4_K_M", alias="MODEL_NAME"
    )

    # پارامترهای تولید متن
    temperature: float = Field(default=0.4, ge=0.0, le=2.0, alias="TEMPERATURE")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, alias="TOP_P")
    max_tokens: int = Field(default=2048, ge=64, le=32768, alias="MAX_TOKENS")
    num_ctx: int = Field(default=8192, ge=512, le=65536, alias="NUM_CTX")
    # مهلت پاسخگویی مدل به ثانیه (۰ = بدون سقف زمانی؛ پاسخ هرچقدر طول بکشد کامل می‌شود)
    llm_timeout: int = Field(default=0, ge=0, le=3600, alias="LLM_TIMEOUT")
    ollama_keep_alive: str = Field(default="2h", alias="OLLAMA_KEEP_ALIVE")

    # [پایدارسازی جریان پاسخ] اگر مدل پس از نخستین تکه، در این مدت (ثانیه) هیچ
    # تکه‌ای تحویل ندهد، جریان با پیام خطای روشن متوقف می‌شود تا چت روی «در حال
    # تایپ» گیر نکند. پیش از نخستین تکه اعمال نمی‌شود (بارگذاری مدل در رم).
    # مقدار ۰ (پیش‌فرض) = نگهبان سکوت خاموش است؛ مدل هرقدر طول بدهد منتظر می‌مانیم
    stream_stall_timeout: int = Field(default=0, ge=0, le=1800, alias="STREAM_STALL_TIMEOUT")
    # [پایدارسازی جریان پاسخ] مهلت رسیدن نخستین تکه پس از درخواست (ثانیه). مدل باید
    # در این مدت بارگذاری شود و اولین تکه را بفرستد؛ اگر مدل هرگز خروجی ندهد، ربات
    # با خطای روشن پاسخ می‌دهد تا کاربر روی «در حال تایپ» بی‌پاسخ نماند.
    # ۰ = بدون سقف (ربات تا ابد منتظر می‌ماند)
    stream_first_token_timeout: int = Field(
        default=300, ge=0, le=7200, alias="STREAM_FIRST_TOKEN_TIMEOUT"
    )
    # سقف کل مدت تولید پاسخ به ثانیه (۰ = بدون سقف)؛ محافظت در برابر مدل‌های بسیار
    # کندی که جریان را «چک» و بی‌پایان ادامه می‌دهند و قفل چت را آزاد نمی‌کنند
    stream_total_timeout: int = Field(default=0, ge=0, le=7200, alias="STREAM_TOTAL_TIMEOUT")
    # [کامل‌کردن پاسخ بریده] اگر پاسخ با سقف توکن بریده شود، چند بار خودکار ادامه
    # داده شود (هر بار با سقف دوبرابر تا ۳۲۷۶۸). ۰ = خاموش؛ پیش‌فرض ۳ بار.
    stream_max_continuations: int = Field(default=3, ge=0, le=10, alias="STREAM_MAX_CONTINUATIONS")

    # مدل بینایی (vision) برای تحلیل عکس‌ها؛ خالی = از مدل فعال استفاده می‌شود
    # (مدل باید از vision پشتیبانی کند، مانند llava یا qwen2.5-vl)
    vision_model: str = Field(default="", alias="VISION_MODEL")
    # نمایش سرعت تولید توکن در پایان پاسخ‌های جریانی (پیش‌فرض خاموش)
    show_speed_stats: bool = Field(default=False, alias="SHOW_SPEED_STATS")

    # حافظه گفتگو
    max_history_turns: int = Field(default=15, ge=1, le=100, alias="MAX_HISTORY_TURNS")
    # سقف تعداد نشست‌هایی که روی دیسک نگه داشته می‌شوند؛ مازاد بر آن،
    # نشست‌های کم‌کارآمدترین حذف می‌شوند تا فایل حافظه بی‌حد رشد نکند (۰ = بدون سقف)
    max_saved_sessions: int = Field(default=5000, ge=0, alias="MAX_SAVED_SESSIONS")

    # حداکثر کاراکتر استخراج‌شده از فایل متنی که به مدل فرستاده می‌شود
    max_file_chars: int = Field(default=6000, ge=500, le=40000, alias="MAX_FILE_CHARS")

    # شخصیت و رفتار
    default_persona: str = Field(default="general", alias="DEFAULT_PERSONA")
    show_thinking: bool = Field(default=False, alias="SHOW_THINKING")

    # کنترل دسترسی
    # شناسه‌های عددی کاربران مجاز، جداشده با کاما. خالی = ربات برای همه باز است.
    allowed_user_ids: str = Field(default="", alias="ALLOWED_USER_IDS")
    # شناسه‌های عددی چت‌های مجاز (مثلاً یک گروه مشخص)؛ همه اعضای این چت‌ها مجازند
    allowed_chat_ids: str = Field(default="", alias="ALLOWED_CHAT_IDS")
    # مالک(ان) ربات؛ /model و پرامپت سفارشی /persona فقط برای آن‌ها فعال است.
    # اگر خالی باشد، اعضای ALLOWED_USER_IDS مالک در نظر گرفته می‌شوند.
    owner_user_ids: str = Field(default="", alias="OWNER_USER_IDS")

    # پوشه وضعیت‌ها
    state_dir: str = Field(default=".state", alias="STATE_DIR")

    # لاگ‌ها
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # مدت زمان اجرای ربات به دقیقه (صفر = بدون محدودیت، برای اجرای ۲۴ ساعته روی GitHub Actions)
    run_duration_minutes: float = Field(default=0.0, ge=0.0, alias="RUN_DURATION_MINUTES")

    # [نگهبان سن پیام] پیام‌هایی که بیش از این تعداد ثانیه پیش فرستاده شده‌اند
    # هنگام تعویض Job صف تلگرام می‌مانند (drop_pending_updates=False).
    # تجربهٔ واقعی روی GitHub Actions: گیت‌هاب بخش زیادی از تریگرهای زمان‌بندی‌شده
    # را دور می‌ریزد و بین دو ران تا حدود ۲۰ ساعت فاصله افتاده است. با سقف
    # قبلی (۹۰ دقیقه) پیام‌هایی که در همین فاصله فرستاده می‌شدند بی‌صدا دور
    # ریخته می‌شدند و کاربر فکر می‌کرد ربات جواب نمی‌دهد. تلگرام خودش آپدیت‌ها
    # را فقط ۲۴ ساعت نگه می‌دارد، پس سقف ۲۴ ساعت (۸۶۴۰۰ ثانیه) عملاً یعنی
    # «هر پیامی که تلگرام تحویل بدهد جواب می‌گیرد» و پیامِ قدیمی‌تر از آن هم
    # دیگر وجود ندارد. ۰ = نگهبان خاموش (همه پیام‌ها پردازش می‌شوند).
    max_update_age_seconds: int = Field(
        default=86400, ge=0, le=86400, alias="MAX_UPDATE_AGE_SECONDS"
    )

    # تنظیمات کلاینت IRC
    irc_enabled: bool = Field(default=False, alias="IRC_ENABLED")
    irc_server: str = Field(default="irc.libera.chat", alias="IRC_SERVER")
    irc_port: int = Field(default=6667, ge=1, le=65535, alias="IRC_PORT")
    irc_channel: str = Field(default="#ai-chat", alias="IRC_CHANNEL")
    irc_nickname: str = Field(default="IRCAIBot", alias="IRC_NICKNAME")
    # استفاده از TLS برای اتصال IRC (برای Libera.Chat معمولاً پورت 6697)
    irc_use_tls: bool = Field(default=False, alias="IRC_USE_TLS")
    # نام‌های مستعار مجاز در IRC، جداشده با کاما؛ خالی = ربات IRC برای همه باز است
    irc_allowed_nicks: str = Field(default="", alias="IRC_ALLOWED_NICKS")

    # داشبورد وب (چت مرورگری + مدیریت نشست‌ها و حافظه)
    web_host: str = Field(default="0.0.0.0", alias="WEB_HOST")
    web_port: int = Field(default=8080, ge=1, le=65535, alias="WEB_PORT")
    # توکن محافظ داشبورد؛ خالی = بدون احراز هویت (فقط استفادهٔ شخصی/محلی)
    web_token: str = Field(default="", alias="WEB_TOKEN")

    # [خلاصه‌سازی خودکار] فشرده‌سازی تاریخچهٔ بلند به‌جای بریدنِ کور
    auto_summarize: bool = Field(default=True, alias="AUTO_SUMMARIZE")
    # آستانهٔ تعداد پیام که بالاتر از آن، قدیمی‌ها خلاصه می‌شوند
    summarize_threshold: int = Field(default=16, ge=4, le=200, alias="SUMMARIZE_THRESHOLD")
    # تعداد پیام‌های آخر که همیشه دست‌نخورده می‌مانند
    summarize_keep_recent: int = Field(default=6, ge=2, le=50, alias="SUMMARIZE_KEEP_RECENT")

    # [پایگاه دانش RAG] ایندکس فایل‌ها و جست‌وجوی معنایی (TF-IDF محلی)
    rag_enabled: bool = Field(default=True, alias="RAG_ENABLED")
    rag_chunk_size: int = Field(default=1200, ge=200, le=8000, alias="RAG_CHUNK_SIZE")
    rag_top_k: int = Field(default=3, ge=1, le=10, alias="RAG_TOP_K")
    # سقف تعداد قطعه‌های هر پایگاه دانش؛ جلوی رشد بی‌حد حافظه را می‌گیرد
    rag_max_chunks: int = Field(default=2000, ge=50, le=20000, alias="RAG_MAX_CHUNKS")

    # [مسابقهٔ دانش] زمان هر پرسش به ثانیه و تعداد پرسش‌های پیش‌فرض هر مسابقه
    quiz_round_seconds: int = Field(default=30, ge=10, le=180, alias="QUIZ_ROUND_SECONDS")
    quiz_questions: int = Field(default=5, ge=1, le=20, alias="QUIZ_QUESTIONS")

    # [صدا] STT/TTS کاملاً محلی (بدون API) — مدل‌ها در اولین استفاده دانلود می‌شوند
    # مدل faster-whisper برای گفتار→متن (مثلاً tiny، base، small، medium)
    stt_model: str = Field(default="small", alias="STT_MODEL")
    # صدای Piper برای متن→گفتار؛ پیش‌فرض: صدای فارسی fa_IR-amir-medium
    tts_voice: str = Field(default="fa_IR-amir-medium", alias="TTS_VOICE")
    # پوشهٔ کش مدل‌های صوتی محلی (Whisper و Piper)
    audio_cache_dir: str = Field(default="~/.cache/ircbot", alias="AUDIO_CACHE_DIR")

    @field_validator("ollama_host")
    @classmethod
    def strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, v: str) -> str:
        return (v or "INFO").strip().upper()

    @field_validator("audio_cache_dir")
    @classmethod
    def normalize_cache_dir(cls, v: str) -> str:
        cleaned = (v or "").strip()
        return cleaned or "~/.cache/ircbot"


def get_settings() -> Settings:
    """دریافت تنظیمات معتبر شده."""
    return Settings()
