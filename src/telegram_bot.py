"""
پیاده‌سازی ربات تلگرام با کتابخانه python-telegram-bot (نسخه ۲۱+ Async).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import random
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputFile,
    Update,
    constants,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, NetworkError, RetryAfter
from telegram.ext import (
    Application,
    ApplicationBuilder,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)

from src.access import AccessPolicy
from src.audio import AudioError, synthesize_speech, transcribe_audio
from src.config import Settings
from src.formatter import (
    MAX_CHUNK_SIZE,
    format_response_with_thinking,
    split_message,
    tidy_markdown,
)
from src.jokes import pick_joke
from src.llm import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    check_ollama_health,
    extract_thinking,
    get_available_models,
    stream_generate,
    strip_thinking_partial,
)
from src.memory import MAX_FACTS_PER_SESSION, MemoryManager
from src.moods import get_mood, list_moods, random_mood
from src.personas import get_persona, list_personas
from src.quiz import (
    QUIZ_CATEGORIES,
    AnswerOutcome,
    QuizEngine,
    QuizRound,
    normalize_category,
    to_persian_digits,
)
from src.rag import KnowledgeStore
from src.summarizer import llm_summarize_with, summarize_conversation

log = logging.getLogger("bot.telegram")

# فاصلهٔ ایمنی اضافه بر زمان اعلام‌شدهٔ تلگرام هنگام محدودیت نرخ
RETRY_AFTER_MARGIN = 0.5

# پیام‌های کنترل دسترسی
ACCESS_DENIED_MESSAGE = "⛔ دسترسی شما به این ربات مجاز نیست."
OWNER_ONLY_MESSAGE = "⛔ این بخش فقط برای مالک ربات در دسترس است."

# ─────────────────────────────── پاسخ‌های بامزهٔ تصادفی ───────────────────────────────
# برای اینکه ربات هر بار یک‌جور و رباتی جواب ندهد، چند لحن شاد داریم و
# یکی از آن‌ها به‌صورت تصادفی انتخاب می‌شود.

# وقتی در گروه فقط ربات را تگ می‌کنند بدون اینکه چیزی بگویند
EMPTY_ADDRESS_REPLIES = (
    "جونم؟ صدام زدی؟ 🤡 بگو در خدمتم!",
    "من اینجام! 📡 صدا ضعیف بود یا داری فکر می‌کنی چی بپرسی؟ 😄",
    "هی! 👋 تگم کردی ولی پیامت رو فراموش کردی؛ بگو ببینم چی لازم داری؟",
    "صدام اومد؟ 🎤 اگه آره بگو، اگه نه یه بار دیگه تگم کن 😂",
    "بله بله، هستم! 🙋‍♂️ سوالت رو بفرست تا بترکونیم!",
)

# پیام‌های موفقیت /new و /clear
RESET_REPLIES = (
    "🧹 **حافظه گفتگو با موفقیت پاک شد.**\nآماده‌ام برای گفتگوی جدید در هر موضوعی که بخواهید!",
    "🧹 **فرمت شد!** حافظه مثل روز اولشه؛ حتی خاطرات بدِ قبلی هم پاک شد 😄 موضوع جدید چیه؟",
    "♻️ **حافظه صفر شد!** مثل RAM بعد از ری‌استارت؛ بزن بریم برای گفتگوی تازه!",
    "✨ **صفحه سفید شد!** من آماده‌ام؛ تو بگو از کجا شروع کنیم 🚀",
)

# پیام‌های موفقیت /undo
UNDO_REPLIES = (
    "↩️ آخرین نوبت گفتگو حذف شد ({removed} پیام). حالا می‌توانید پرسش را اصلاح کنید.",
    "🗑️ **اوپس!** پرسش و پاسخ آخر رفت سطل زباله ({removed} پیام)؛ دوباره بپرس تا بهترش کنم 😄",
    "↩️ **برگشت به عقب!** {removed} پیام آخر حذف شد؛ این بار درستش می‌کنیم 💪",
)

# خط پایانی خوش‌آمد /start (گزینه‌های بامزه به‌صورت تصادفی)
START_FOOTERS = (
    "💬 برای شروع، کافی است پرسش یا درخواست خود را در قالب یک پیام ارسال کنید.",
    "💬 همین که بود؟ یه پیام بنویس تا جادو شروع بشه 🪄",
    "💬 منتظر پیام بعدیتم! بپرس، بگو، یا فقط اومدی اوقاتت خوش بشه 😄",
    "💬 قانون ما ساده‌ست: تو بپرس، من پاسخ بدم، تو بخندی 🤝",
)

# پیام نوبت در صف وقتی پیام تازه‌ای در حالی می‌رسد که ربات هنوز مشغول پیام قبلیِ همین چت است
QUEUE_WAITING_MESSAGE = "⏳ پیامت رو دیدم! بزودی جوابش رو می‌دم؛ نوبتت در صف: {position}"

# پیام «در حال فکر کردن» حین استریم (هر بار یکی از این‌ها)
THINKING_PLACEHOLDERS = (
    "⏳ در حال فکر کردن…",
    "🧠 دارم به عمیق‌ترین لایه‌های ذهنم نگاه می‌کنم…",
    "🔮 کرهٔ بلورین در حال چرخش…",
    "☕ یه قهوه الکی می‌خورم و فکر می‌کنم…",
)

# ─────────────────────────────── مسابقهٔ دانش ───────────────────────────────
# ایموجی شماره‌گذاری گزینه‌ها؛ با آن callback_data (فقط شمارهٔ گزینه) کوتاه می‌ماند
QUIZ_OPTION_EMOJI = ("1️⃣", "2️⃣", "3️⃣", "4️⃣")

# فاصلهٔ به‌روزرسانی تایمر زندهٔ مسابقه (ثانیه)
QUIZ_TICK_SECONDS = 5.0
# حداقل فاصله بین دو ویرایش متنِ یک دور (محدودیت نرخ ویرایش تلگرام)
QUIZ_MIN_REFRESH = 1.0
# سقف تعداد پرسشی که در یک مسابقه پرسیده می‌شود
QUIZ_MAX_LENGTH = 20

QUIZ_TITLE = "🧠 مسابقهٔ دانش IRCbot"

# واکنش بامزه به پاسخ نادرست (روایتِ بازی!)
QUIZ_WRONG_REPLIES = (
    "{name} گفت {choice} 😬 نزدیک بود، ولی نه!",
    "{name} با اطمینان تمام {choice} رو زد 💀 اشتباه بود رفیق!",
    "{name} رفت سراغ {choice}… و تلگرام سکوت کرد 🗿",
    "{name} زد {choice}؛ داور می‌گه نه ✋😂",
)

# واکنش به پاسخ درست، بر اساس امتیاز کسب‌شده
QUIZ_CORRECT_REPLIES = (
    "🎯 **{name} درست زد!** +{points} امتیاز",
    "⚡ **{name} مثل برق جواب داد!** +{points} امتیاز",
    "🔥 **{name} ترکوند!** +{points} امتیاز",
)

# جملهٔ پایانی جمع‌بندی مسابقه
QUIZ_END_FOOTERS = (
    "🏆 دفعهٔ بعد هم می‌بینمتون؛ رکوردها ثبت شد!",
    "📈 جدول امتیازها همیشه با `/quiz top` در دسترسه.",
    "🎬 پایان پردهٔ اول؛ پردهٔ بعد `/quiz`!",
)

# پسوندهای متنی قابل ارسال به مدل و سقف حجم فایل
SUPPORTED_DOCUMENT_SUFFIXES = frozenset(
    {
        ".c",
        ".cpp",
        ".csv",
        ".go",
        ".h",
        ".html",
        ".ini",
        ".java",
        ".js",
        ".json",
        ".jsx",
        ".log",
        ".md",
        ".markdown",
        ".py",
        ".rs",
        ".rst",
        ".sh",
        ".sql",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
    }
)
MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _decode_document(raw: bytes) -> str:
    """رمزگشایی فایل متنی؛ BOM یونیکد، UTF-8 و در نهایت جایگزینی بایت‌های نامعتبر."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


def _retry_after_seconds(exc: RetryAfter) -> float:
    """تبدیل retry_after (int یا timedelta) به ثانیه، با کمی حاشیهٔ ایمنی."""
    value = exc.retry_after
    seconds = value.total_seconds() if isinstance(value, timedelta) else float(value)
    return seconds + RETRY_AFTER_MARGIN


def _plain_text_for_speech(text: str) -> str:
    """پاک‌کردن نشانه‌های Markdown از متن تا صوت طبیعی‌تر خوانده شود."""
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_#>~]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:4096]


class TelegramLLMBot:
    # فاصله بین ویرایش‌های پیش‌نمایش استریم (تلگرام محدودیت نرخ ویرایش پیام دارد)
    STREAM_EDIT_INTERVAL = 1.5
    # حداکثر تلاش برای ارسال/ویرایش پیام وقتی تلگرام محدودیت نرخ اعمال می‌کند
    MAX_SEND_ATTEMPTS = 3

    def __init__(self, settings: Settings, memory: MemoryManager):
        self.settings = settings
        self.memory = memory
        self.app: Application | None = None
        # هر چت قفل خودش را دارد تا پیام‌های هم‌زمان چند فراخوانی موازی مدل نسازند
        self._chat_locks: dict[int, asyncio.Lock] = {}
        # تعداد پیام‌های در انتظار هر چت؛ برای گفتن «نوبتت در صف: N» به پیام‌های تازه
        self._queue_waiters: dict[int, int] = {}
        # گزینه‌های فعلی /model برای هر چت؛ callback_data تلگرام محدود به ۶۴ بایت است
        self._model_choices: dict[int, list[str]] = {}
        # آخرین جوک گفته‌شده تا /joke پشت‌سرهم یک جوک را تکرار نکند
        self._last_joke: str | None = None
        # آخرین ری‌اکشن هر چت، تا ری‌اکشن پشت‌سرهم یکسان نباشد
        self._last_reaction: dict[int, str] = {}
        # پایگاه دانش RAG هر چت (ایندکس فایل‌ها + جست‌وجوی معنایی محلی)
        self.knowledge = KnowledgeStore(chunk_size=settings.rag_chunk_size)
        # موتور مسابقهٔ دانش: بانک پرسش + جدول امتیاز ماندگار (کاملاً محلی)
        self.quiz = QuizEngine(
            state_dir=settings.state_dir,
            round_seconds=settings.quiz_round_seconds,
            questions_per_match=settings.quiz_questions,
        )
        # تسک تایمر هر چت و متنِ آخرین نمایش هر دور (برای ویرایش کم‌هزینه)
        self._quiz_timers: dict[int, asyncio.Task] = {}
        self._quiz_state: dict[int, dict[str, Any]] = {}
        self._quiz_lock = asyncio.Lock()
        # allowlist کاربران/چت‌ها و مالک ربات
        self.access = AccessPolicy.from_settings(settings)

        if not self.access.restricted:
            log.warning(
                "ALLOWED_USER_IDS/ALLOWED_CHAT_IDS خالی است؛ ربات برای همهٔ کاربران باز است."
            )
        elif not self.access.owner_user_ids:
            log.warning(
                "هیچ مالکی تعیین نشده است؛ /model و پرامپت سفارشی /persona "
                "برای هیچ کاربری فعال نخواهد بود."
            )

    def _lock_for(self, chat_id: int) -> asyncio.Lock:
        """قفل مخصوص هر چت؛ تا پایان پاسخ پیام قبلی، پیام بعدی همان چت صبر می‌کند."""
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        return lock

    def _leave_queue(self, chat_id: int) -> None:
        """کم کردن شمارندهٔ منتظران چت وقتی پیامی از صف به پردازش رسید."""
        remaining = self._queue_waiters.get(chat_id, 0) - 1
        if remaining > 0:
            self._queue_waiters[chat_id] = remaining
        else:
            self._queue_waiters.pop(chat_id, None)

    async def _call_with_retry(self, method: Any, **kwargs: Any) -> Any:
        """فراخوانی متد Bot با صبر و تلاش دوباره در محدودیت نرخ یا خطای موقت شبکه.

        خطاهای دائمی API (BadRequest) هرگز تلاش مجدد نمی‌شوند؛ تکرار درخواست یکسان
        فقط زمان را تلف می‌کند و تحویل پاسخ را عقب می‌اندازد.
        """
        for attempt in range(1, self.MAX_SEND_ATTEMPTS + 1):
            try:
                return await method(**kwargs)
            except RetryAfter as exc:
                if attempt == self.MAX_SEND_ATTEMPTS:
                    raise
                wait = _retry_after_seconds(exc)
                log.warning(
                    "تلگرام محدودیت نرخ اعمال کرد؛ %.1f ثانیه صبر و تلاش دوباره (%d/%d).",
                    wait,
                    attempt,
                    self.MAX_SEND_ATTEMPTS - 1,
                )
                await asyncio.sleep(wait)
            except NetworkError as exc:
                # نکتهٔ مهم: در PTB کلاس BadRequest زیرکلاس NetworkError است، اما خطای
                # دائمی API محسوب می‌شود (متن نامعتبر، پیام/چت حذف‌شده، ربات مسدود و…)
                # و تلاش دوباره روی همان درخواست بی‌فایده است. تنها قطعی موقت واقعی
                # شبکه/تایم‌اوت شایستهٔ صبر و تلاش دوباره است.
                if isinstance(exc, BadRequest) or attempt == self.MAX_SEND_ATTEMPTS:
                    raise
                wait = float(attempt)
                log.warning(
                    "ارتباط موقت با تلگرام گسسته شد (%s)؛ %.1f ثانیه صبر و تلاش دوباره.",
                    type(exc).__name__,
                    wait,
                )
                await asyncio.sleep(wait)

    async def _auto_stop(self, app: Application, minutes: float) -> None:
        """خاموش‌سازی تمیز ربات پس از مدت مشخص (برای چرخش بین Jobهای GitHub Actions)."""
        await asyncio.sleep(minutes * 60)
        log.info("زمان اجرای برنامه‌ریزی‌شده (%.0f دقیقه) به پایان رسید؛ خاموش‌سازی تمیز...", minutes)
        # stop_running تنها راه رسمی متوقف‌کردن run_polling از داخل یک Task است؛
        # فراخوانی app.stop() اینجا باعث Deadlock می‌شد (stop منتظر خودِ همین Task می‌ماند).
        app.stop_running()

    async def _post_init(self, app: Application) -> None:
        """تنظیم کارهای اولیه پس از ساخت اپلیکیشن و راه‌اندازی Event Loop."""
        # بررسی اتصال اولیه به Ollama
        try:
            is_alive = await check_ollama_health(self.settings.ollama_host)
            if not is_alive:
                log.warning(
                    "⚠️ هشدار: سرویس اولاما در %s در دسترس نیست! "
                    "ربات اجرا می‌شود، اما برای دریافت پاسخ باید سرویس Ollama در حال اجرا باشد.",
                    self.settings.ollama_host,
                )
            else:
                models = await get_available_models(self.settings.ollama_host)
                log.info("✅ اتصال به Ollama برقرار است. مدل‌های یافت‌شده: %s", models)
                if self.settings.model_name not in models:
                    log.warning(
                        "⚠️ توجه: مدل '%s' در اولاما دانلود نشده است. "
                        "می‌توانید با دستور `ollama pull %s` آن را دریافت کنید.",
                        self.settings.model_name,
                        self.settings.model_name,
                    )
        except Exception as exc:
            log.warning("بررسی اولیه Ollama با خطا مواجه شد: %s", exc)

        if self.settings.run_duration_minutes > 0:
            app.create_task(self._auto_stop(app, self.settings.run_duration_minutes))
            log.info(
                "ربات برای مدت %.0f دقیقه اجرا می‌شود و سپس جایش را به نوبت بعدی Actions می‌دهد.",
                self.settings.run_duration_minutes,
            )

        # هویت ربات برای تشخیص منشن در گروه‌ها؛ لاگ شدن آن در شروع اجرا،
        # عیب‌یابی «پاسخ ندادن ربات در گروه» را ساده می‌کند
        try:
            username = app.bot.username or ""
        except Exception:  # noqa: BLE001 - هویت ربات هنوز کش نشده باشد
            username = ""
        if username:
            log.info("🤖 ربات تلگرام به‌عنوان @%s فعال شد.", username)
            log.info(
                "👥 در گروه‌ها فقط با منشن @%s یا ریپلای روی پیام ربات پاسخ می‌دهد؛"
                " اگر ربات به منشن پاسخ نمی‌دهد، Group Privacy را در BotFather بررسی کنید"
                " (/mybots ← Bot Settings ← Group Privacy) یا ربات را ادمین گروه کنید.",
                username,
            )
        else:
            log.warning(
                "⚠️ ربات نام کاربری (username) ندارد؛ منشن در گروه‌ها کار نمی‌کند."
                " یک username از طریق BotFather تعیین کنید."
            )

    def build_application(self) -> Application:
        """ساخت و پیکربندی اپلیکیشن ربات تلگرام."""
        app = (
            ApplicationBuilder()
            .token(self.settings.telegram_bot_token)
            .post_init(self._post_init)
            .build()
        )

        # گروه -۱ پیش از همهٔ هندلرها اجرا می‌شود تا کاربر/چت غیرمجاز کاملاً بلاک شود
        app.add_handler(TypeHandler(Update, self._guard_access), group=-1)

        # ثبت دستورات
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_help))
        app.add_handler(CommandHandler(["new", "clear", "reset"], self.cmd_reset))
        app.add_handler(CommandHandler("model", self.cmd_model))
        app.add_handler(CommandHandler("persona", self.cmd_persona))
        app.add_handler(CommandHandler(["history", "stats"], self.cmd_history))
        app.add_handler(CommandHandler("export", self.cmd_export))
        app.add_handler(CommandHandler("undo", self.cmd_undo))
        app.add_handler(CommandHandler("id", self.cmd_id))
        app.add_handler(CommandHandler("joke", self.cmd_joke))
        app.add_handler(CommandHandler("remember", self.cmd_remember))
        app.add_handler(CommandHandler("forget", self.cmd_forget))
        app.add_handler(CommandHandler("memories", self.cmd_memories))
        app.add_handler(CommandHandler("mood", self.cmd_mood))
        app.add_handler(CommandHandler("tts", self.cmd_tts))
        app.add_handler(CommandHandler("recall", self.cmd_recall))
        app.add_handler(CommandHandler("knowledge", self.cmd_knowledge))
        app.add_handler(CommandHandler("quiz", self.cmd_quiz))

        # ثبت رویداد دکمه‌های شیشه‌ای
        app.add_handler(CallbackQueryHandler(self.handle_callback))

        # ثبت دریافت پیام متنی، عکس، صوت و فایل‌های متنی
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text_message))
        app.add_handler(MessageHandler(filters.PHOTO, self.handle_photo))
        app.add_handler(MessageHandler(filters.VOICE, self.handle_voice))
        app.add_handler(MessageHandler(filters.Document.ALL, self.handle_document))

        self.app = app
        return app

    # ---------------------------------------------------------------- کنترل دسترسی

    async def _drop_stale_update(self, update: Update) -> bool:
        """پیام کهنه را بی‌پاسخ رها می‌کند؛ True یعنی آپدیت باید متوقف شود.

        با drop_pending_updates=False پیام‌های دورهٔ تعویض Job در صف تلگرام
        می‌مانند و اجرای بعدی می‌گیردشان. ولی اگر جاب کشته شود یا کش مدل
        خراب باشد، صف می‌تواند ساعت‌ها پیام کهنه جمع کند؛ اجرای بعدی اگر
        همه را پردازش کند پشت پاسخ‌های قدیمی گیر می‌کند و تازه‌ها دیر می‌رسند.
        پس پیامِ قدیمی‌تر از MAX_UPDATE_AGE_SECONDS بی‌صدا رد می‌شود (۰ = خاموش).
        پیش‌فرض آن ۲۴ ساعت است، یعنی همان مدت‌زمانی که تلگرام آپدیت‌ها را نگه
        می‌دارد: هر پیامی که تلگرام تحویل بدهد جواب می‌گیرد. سقف قبلی (۹۰ دقیقه)
        پیام‌های دورهٔ آفلاین بودنِ چندساعته را بی‌صدا دور می‌ریخت و کاربر فکر
        می‌کرد ربات جواب نمی‌دهد.
        کلیک دکمه (CallbackQuery) استثناست: تاریخ خودِ کلیک را پیام همراه ندارد
        و effective_message آن، پیام اصلیِ روزهاست؛ سن پیام اصلی معیار کهنگی
        کلیک نیست. کلیک تازه روی دکمهٔ قدیمی همیشه عبور می‌کند، و کلیکِ کهنه
        در صف هم گذرنامهٔ خودِ آپدیت است که PTB پشت سر هم تحویل می‌دهد.
        """
        if not self.settings.max_update_age_seconds:
            return False
        if update.callback_query is not None:
            return False
        message = update.effective_message
        sent_at = getattr(message, "date", None) if message is not None else None
        if sent_at is None:
            return False
        if sent_at.tzinfo is None:
            sent_at = sent_at.replace(tzinfo=UTC)
        age = (datetime.now(UTC) - sent_at).total_seconds()
        if age > self.settings.max_update_age_seconds:
            log.info(
                "پیام کهنه رد شد (سن %.0f ثانیه؛ سقف %d ثانیه).",
                age,
                self.settings.max_update_age_seconds,
            )
            return True
        return False

    async def _guard_access(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """رد کردن پیام کهنه و کاربر/چت خارج از allowlist پیش از رسیدن به هر هندلری."""
        if await self._drop_stale_update(update):
            raise ApplicationHandlerStop
        chat = update.effective_chat
        if chat is None:
            return

        user = update.effective_user
        user_id = user.id if user else None
        if self.access.is_allowed(user_id, chat.id):
            return

        log.warning("دسترسی رد شد: کاربر %s در چت %s", user_id, chat.id)
        # در گروه‌ها سکوت می‌کنیم تا ربات به پیام‌های بی‌ربط هم پاسخ/اخطار ندهد
        if chat.type == constants.ChatType.PRIVATE:
            await self._send_safe_message(update, ACCESS_DENIED_MESSAGE)
        raise ApplicationHandlerStop

    async def _require_owner(self, update: Update) -> bool:
        """اگر کاربر مالک نباشد، پیام «فقط مالک» می‌فرستد و False برمی‌گرداند."""
        user = update.effective_user
        if self.access.is_owner(user.id if user else None):
            return True
        await self._send_safe_message(update, OWNER_ONLY_MESSAGE)
        return False

    # ---------------------------------------------------------------- دستورات

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """پیام خوش‌آمدگویی و معرفی امکانات ربات."""
        chat_id = update.effective_chat.id
        active_model = self.memory.get_model(chat_id, self.settings.model_name)
        active_persona = get_persona(self.memory.get_or_create_session(chat_id).persona_id)

        keyboard = [
            [
                InlineKeyboardButton("💬 گفتگوی جدید", callback_data="btn_new_chat"),
                InlineKeyboardButton("🎭 انتخاب شخصیت", callback_data="btn_personas"),
            ],
            [
                InlineKeyboardButton("🧠 مدل‌های موجود", callback_data="btn_models"),
                InlineKeyboardButton("📊 وضعیت حافظه", callback_data="btn_stats"),
            ],
            [
                InlineKeyboardButton("🧠 مسابقهٔ دانش", callback_data="quiz_start"),
                InlineKeyboardButton("🏆 جدول امتیاز", callback_data="quiz_top"),
            ],
            [
                InlineKeyboardButton("📖 راهنمای دستورات", callback_data="btn_help"),
            ],
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)

        text = (
            "👋 **درود! به دستیار هوشمند و همه‌منظوره محلی خوش آمدید.**\n\n"
            "این ربات مستقیماً به مدل‌های زبانی پیشرفته محلی (Ollama) متصل است و هیچ محدودیتی در موضوع گفتگو ندارد.\n\n"
            f"🔹 **مدل فعال فعلی:** `{active_model}`\n"
            f"🔹 **شخصیت فعال:** {active_persona.icon} {active_persona.name}\n\n"
            "✨ **قابلیت‌ها:**\n"
            "• حافظه مکالمه و پاسخ‌دهی پیوسته به گفتگوها\n"
            "• حافظهٔ ماندگار با `/remember`؛ چیزهایی که باید همیشه یادم بماند\n"
            "• تحلیل عکس و فایل 📸📎\n"
            "• پاسخ صوتی محلی به پیام‌های صوتی 🎤🔊\n"
            "• پاسخ به سوالات علمی، برنامه‌نویسی، نگارش، تحلیل و ترجمه\n"
            "• پشتیبانی از مدل‌های استدلالی (مانند DeepSeek-R1 و Qwen 2.5)\n"
            "• تغییر سریع شخصیت یا مدل با دکمه‌های شیشه‌ای\n"
            "• `/joke` هم داریم برای وقتی که جدی گرفتنش سخت می‌شه 😂\n\n"
            f"{random.choice(START_FOOTERS)}"
        )

        await self._send_safe_message(update, text, reply_markup=reply_markup)

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """راهنمای کامل دستورات."""
        text = (
            "📚 **راهنمای استفاده از ربات هوش مصنوعی:**\n\n"
            "• `/new` یا `/clear` یا `/reset` : پاک‌سازی تاریخچه گفتگو و آغاز موضوع جدید\n"
            "• `/model` : مشاهده یا تغییر مدل زبانی فعال\n"
            "• `/persona` : تغییر سبک پاسخگویی (برنامه‌نویس، علمی، ادبی، و...)\n"
            "• `/persona متن دلخواه` و `/model` : فقط برای مالک ربات 👑\n"
            "• `/history` : مشاهده تعداد پیام‌ها و آمار گفتگوی فعلی\n"
            "• `/export` : دریافت تاریخچه گفتگو به صورت فایل Markdown\n"
            "• `/undo` : حذف آخرین نوبت گفتگو (پرسش و پاسخ اخیر)\n"
            "• `/id` : نمایش شناسهٔ عددی چت و کاربر (برای تنظیم فهرست دسترسی)\n"
            "• `/remember متن` : ذخیرهٔ یک واقعیت ماندگار که همیشه به یاد می‌ماند 🧠\n"
            "• `/memories` : فهرست واقعیت‌های ماندگار این گفتگو\n"
            "• `/forget شماره یا متن` : حذف یک واقعیت ماندگار\n"
            "• `/mood` : حالت مزاج — لایهٔ لحن روی شخصیت (شاعرانه، فیلسوفانه، قصه‌گو…) 🎭\n"
            "• `/recall پرسش` : پرسیدن از پایگاه دانش (فایل‌های ایندکس‌شده) 📚\n"
            "• `/knowledge` : وضعیت پایگاه دانش؛ پاک‌سازی با `clear`\n"
            "• `/tts متن` : خواندن متن به‌صورت پیام صوتی 🔊\n"
            "• `/joke` : یک جوک تازه و بی‌استرس! 😂\n"
            "• `/quiz` : مسابقهٔ دانش چهارگزینه‌ای با تایمر و جدول امتیاز 🧠\n"
            "  (`/quiz science` · `/quiz top` · `/quiz stop`)\n"
            "• `/help` : نمایش همین راهنما\n\n"
            "📎 یک فایل متنی (txt، md، py، json، csv و…) هم می‌توانید بفرستید تا \n"
            "دربارهٔ محتوایش پاسخ بدهم — خودکار برای `/recall` ایندکس می‌شود.\n"
            "📸 یا یک عکس بفرستید تا ببینم و توصیف کنم!\n"
            "🎤 یا پیام صوتی بفرستید تا گوش کنم و جواب بدهم.\n\n"
            "💡 **نکات کاربردی:**\n"
            "۱. ربات دارای حافظه است؛ یعنی می‌توانید به پیام‌های قبلی ارجاع دهید (مثال: «کد بالا را به پایتون بازنویسی کن»). نکته‌های مهم هم با `/remember` برای همیشه می‌مانند.\n"
            "۲. هر زمان که موضوع صحبت عوض شد، برای عملکرد بهتر از دستور `/new` استفاده کنید (حافظهٔ ماندگار پاک نمی‌شود).\n"
            "۳. تمام کدهای برنامه‌نویسی در قالب بلوک‌های خوانا با قابلیت کپی آسان ارسال می‌شوند."
        )
        await self._send_safe_message(update, text)

    async def cmd_reset(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """پاک کردن حافظه گفتگو."""
        chat_id = update.effective_chat.id
        self.memory.clear(chat_id)
        await self._send_safe_message(update, random.choice(RESET_REPLIES))

    async def cmd_model(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """نمایش و تغییر مدل فعال (فقط مالک)."""
        if not await self._require_owner(update):
            return

        chat_id = update.effective_chat.id
        current_model = self.memory.get_model(chat_id, self.settings.model_name)

        available_models = await get_available_models(self.settings.ollama_host)

        buttons = []
        if available_models:
            # نام مدل‌های جدید (مثل hf.co/...) از سقف ۶۴ بایتی callback_data بیشتر می‌شود،
            # بنابراین فقط شمارهٔ گزینه در دکمه ذخیره و فهرست در حافظه نگه داشته می‌شود
            choices = list(available_models)
            self._model_choices[chat_id] = choices
            for index, model_name in enumerate(choices):
                mark = " ✅" if model_name == current_model else ""
                buttons.append(
                    [
                        InlineKeyboardButton(
                            f"{model_name}{mark}", callback_data=f"set_model:{index}"
                        )
                    ]
                )
        else:
            buttons.append(
                [InlineKeyboardButton("⚠️ مدلی در اولاما یافت نشد", callback_data="none")]
            )

        if current_model != self.settings.model_name:
            buttons.append(
                [
                    InlineKeyboardButton(
                        "🔄 بازگشت به پیش‌فرض سیستم", callback_data="reset_model_default"
                    )
                ]
            )

        reply_markup = InlineKeyboardMarkup(buttons)
        text = (
            f"🧠 **تنظیمات مدل زبانی (LLM):**\n\n"
            f"• **مدل فعال فعلی شما:** `{current_model}`\n"
            f"• **مدل پیش‌فرض سرور:** `{self.settings.model_name}`\n"
            f"• **آدرس اولاما:** `{self.settings.ollama_host}`\n\n"
            "برای تغییر مدل، یکی از گزینه‌های دانلود شده زیر را انتخاب کنید:"
        )
        await self._send_safe_message(update, text, reply_markup=reply_markup)

    async def cmd_persona(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """انتخاب شخصیت و سبک پاسخگویی."""
        chat_id = update.effective_chat.id

        # بررسی آرگومان‌های سفارشی: مثلاً /persona custom متن دلخواه (فقط مالک)
        if context.args and len(context.args) > 0:
            if not await self._require_owner(update):
                return
            custom_text = " ".join(context.args)
            self.memory.set_custom_prompt(chat_id, custom_text)
            await self._send_safe_message(
                update, f"✅ **پرامپت سیستمی سفارشی شما ثبت شد:**\n\n_{custom_text}_"
            )
            return

        session = self.memory.get_or_create_session(chat_id)
        current_pid = session.persona_id

        buttons = []
        for p in list_personas():
            is_current = p.id == current_pid and not session.custom_system_prompt
            label = f"{p.icon} {p.name}" + (" ✅" if is_current else "")
            buttons.append([InlineKeyboardButton(label, callback_data=f"set_persona:{p.id}")])

        reply_markup = InlineKeyboardMarkup(buttons)
        text = (
            "🎭 **انتخاب سبک و شخصیت دستیار:**\n\n"
            "شما می‌توانید نحوه و زاویه دید پاسخگویی مدل را مطابق نیاز خود تنظیم کنید:\n\n"
        )
        for p in list_personas():
            text += f"• **{p.icon} {p.name}:** {p.description}\n"

        text += "\n💡 همچنین می‌توانید با ارسال دستور زیر پرامپت اختصاصی خود را اعمال کنید:\n`/persona متن پرامپت دلخواه شما`"

        await self._send_safe_message(update, text, reply_markup=reply_markup)

    async def cmd_history(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """نمایش آمار حافظه چت."""
        chat_id = update.effective_chat.id
        stats = self.memory.get_stats(chat_id)
        current_model = self.memory.get_model(chat_id, self.settings.model_name)
        persona = get_persona(stats["persona_id"])

        text = (
            "📊 **وضعیت نشست گفتگوی جاری:**\n\n"
            f"• **تعداد نوبت‌های گفتگو:** {stats['turns']} از حداکثر {self.settings.max_history_turns}\n"
            f"• **کل پیام‌های نگه‌داری‌شده:** {stats['messages_count']}\n"
            f"• **مدل در حال استفاده:** `{current_model}`\n"
            f"• **شخصیت پاسخگویی:** {persona.icon} {persona.name}\n"
        )
        if stats["has_custom_prompt"]:
            text += "• **نوع پرامپت:** سفارشی کاربر ✍️\n"

        keyboard = [[InlineKeyboardButton("🧹 پاک‌سازی حافظه", callback_data="btn_new_chat")]]
        await self._send_safe_message(update, text, reply_markup=InlineKeyboardMarkup(keyboard))

    async def cmd_export(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """ارسال تاریخچه گفتگو به صورت فایل Markdown."""
        chat_id = update.effective_chat.id
        history = self.memory.get_history(chat_id)
        if not history:
            await self._send_safe_message(update, "📭 هنوز گفتگویی برای خروجی گرفتن وجود ندارد.")
            return

        active_model = self.memory.get_model(chat_id, self.settings.model_name)
        lines = [
            "# تاریخچه گفتگو\n",
            f"- شناسهٔ چت: `{chat_id}`",
            f"- مدل: `{active_model}`",
            f"- تعداد پیام: {len(history)}\n",
        ]
        for msg in history:
            label = {"user": "👤 کاربر", "assistant": "🤖 دستیار"}.get(msg.role, msg.role)
            lines.append(f"## {label}\n{msg.content}\n")

        payload = "\n".join(lines).encode("utf-8")
        try:
            await self._call_with_retry(
                update.get_bot().send_document,
                chat_id=chat_id,
                # bytes (نه استریم): اگر تلگرام محدودیت نرخ بدهد، تلاش دوباره باید از اول بخواند
                document=payload,
                filename=f"chat-{chat_id}.md",
                caption=f"📄 تاریخچه گفتگو ({len(history)} پیام)",
            )
        except Exception as exc:
            log.error("ارسال فایل تاریخچه ناموفق بود: %s", exc)
            await self._send_safe_message(update, "❌ ارسال فایل تاریخچه ناموفق بود.")

    async def cmd_undo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """حذف آخرین نوبت گفتگو (پیام کاربر و پاسخ دستیار)."""
        chat_id = update.effective_chat.id
        # همان قفل چت: حذف وسط یک پاسخ در حال تولید نباید ترتیب تاریخچه را خراب کند
        async with self._lock_for(chat_id):
            removed = self.memory.remove_last_turn(chat_id)
        if not removed:
            await self._send_safe_message(update, "🤷 چیزی برای حذف کردن وجود ندارد.")
            return
        await self._send_safe_message(update, random.choice(UNDO_REPLIES).format(removed=removed))

    async def cmd_id(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """نمایش شناسه‌های عددی چت و کاربر برای پیکربندی allowlist."""
        chat = update.effective_chat
        if chat is None:
            return
        user = update.effective_user

        lines = [
            "🆔 **شناسه‌های این گفتگو** (برای تنظیم `ALLOWED_USER_IDS` و `ALLOWED_CHAT_IDS`):",
            "",
            f"• شناسهٔ چت: `{chat.id}`",
        ]
        if user is not None:
            username = f"@{user.username}" if user.username else "—"
            if self.access.is_owner(user.id):
                status = "✅ دسترسی دارد (مالک ربات 👑)"
            elif self.access.is_allowed(user.id, chat.id):
                status = "✅ دسترسی دارد"
            else:
                status = "⛔ دسترسی ندارد"
            lines.append(f"• شناسهٔ کاربر: `{user.id}`")
            lines.append(f"• نام کاربری: {username}")
            lines.append(f"• وضعیت دسترسی شما: {status}")

        await self._send_safe_message(update, "\n".join(lines))

    async def cmd_joke(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """جوک تصادفی از بانک جوک‌ها؛ آنی و بدون فراخوانی مدل."""
        self._last_joke = pick_joke(self._last_joke)
        await self._send_safe_message(
            update,
            f"😂 {self._last_joke}\n\n_بیشتر می‌خوای؟ مستقیم ازم بپرس یا یه `/joke` دیگه بزن!_",
        )

    # ---------------------------------------------------------------- حافظهٔ ماندگار

    async def cmd_remember(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """ذخیرهٔ یک واقعیت ماندگار که در همهٔ گفتگوهای آینده به یاد می‌ماند."""
        chat_id = update.effective_chat.id
        if not context.args:
            await self._send_safe_message(
                update,
                "✍️ استفاده: `/remember من برنامه‌نویس پایتون هستم`\n"
                "این اطلاعات در همهٔ گفتگوهای آیندهٔ این چت به یاد می‌ماند.",
            )
            return
        fact = " ".join(context.args)
        status = self.memory.add_fact(chat_id, fact)
        if status == "duplicate":
            await self._send_safe_message(update, "🤓 این واقعیت قبلاً ذخیره شده است.")
        elif status == "full":
            await self._send_safe_message(
                update,
                f"📚 سقف {MAX_FACTS_PER_SESSION} واقعیت ماندگار پر است؛ "
                "با `/forget` قدیمی‌ها را پاک کنید.",
            )
        else:
            await self._send_safe_message(
                update,
                "🧠 **ذخیره شد!** این نکته در همهٔ گفتگوهای آیندهٔ این چت به یاد می‌ماند:\n\n"
                f"«{fact}»",
            )

    async def cmd_memories(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """نمایش فهرست واقعیت‌های ماندگار این گفتگو."""
        chat_id = update.effective_chat.id
        facts = self.memory.get_facts(chat_id)
        if not facts:
            await self._send_safe_message(
                update,
                "📭 هنوز واقعیت ماندگاری ذخیره نکرده‌اید.\n"
                "با `/remember متن` چیزی را برای همیشه به خاطر بسپارم!",
            )
            return
        lines = ["🧠 **حافظهٔ ماندگار این گفتگو:**\n"]
        lines.extend(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
        lines.append("\n_حذف با `/forget شماره` یا `/forget متن دقیق`_")
        await self._send_safe_message(update, "\n".join(lines))

    async def cmd_forget(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """حذف یک واقعیت ماندگار با شماره یا متن دقیق."""
        chat_id = update.effective_chat.id
        if not context.args:
            await self._send_safe_message(
                update,
                "استفاده: `/forget 1` (شماره از `/memories`) یا `/forget متن دقیق`",
            )
            return
        key = " ".join(context.args)
        removed = self.memory.forget_fact(chat_id, key)
        if removed is not None:
            await self._send_safe_message(update, f"🗑️ «{removed}» از حافظهٔ ماندگار حذف شد.")
        else:
            await self._send_safe_message(
                update,
                "🤷 این مورد در حافظهٔ ماندگار پیدا نشد؛ فهرست را با `/memories` ببینید.",
            )

    # ---------------------------------------------------------------- حالت مزاج (/mood)
    async def cmd_mood(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """تغییر حالت مزاج — لایهٔ لحن که روی شخصیت نشانده می‌شود."""
        chat_id = update.effective_chat.id
        current = get_mood(self.memory.get_mood(chat_id))
        args = context.args or []

        if not args:
            lines = ["🎭 **حالت‌های مزاج** (لایهٔ لحن روی شخصیت):", ""]
            for mood in list_moods():
                marker = "✅" if mood.id == current.id else "•"
                lines.append(
                    f"{marker} `{mood.id}` {mood.icon} **{mood.name}** — {mood.description}"
                )
            lines.append("")
            lines.append(
                f"مزاج فعلی: {current.icon} **{current.name}**\n"
                "استفاده: `/mood poetic` · `/mood random` · `/mood none`"
            )
            await self._send_safe_message(update, "\n".join(lines))
            return

        key = " ".join(args).strip().lower()
        if key in ("random", "تصادفی", "surprise", "یوه"):
            mood = random_mood(exclude=None if current.id == "none" else current.id)
        elif key in ("none", "عادی", "حذف", "off", "خاموش"):
            self.memory.set_mood(chat_id, "none")
            await self._send_safe_message(update, "😐 حالت مزاج خاموش شد؛ به لحن پیش‌فرض برگشتیم.")
            return
        else:
            # تطبیق با شناسهٔ انگلیسی یا نام فارسی
            mood = next(
                (m for m in list_moods() if m.id == key or m.name == " ".join(args).strip()),
                None,
            )
            if mood is None:
                await self._send_safe_message(
                    update, "🤷 این مزاج وجود ندارد؛ فهرست را با `/mood` ببینید."
                )
                return

        self.memory.set_mood(chat_id, mood.id)
        await self._send_safe_message(
            update,
            f"{mood.icon} **مزاج عوض شد: {mood.name}!**\n_{mood.description}_\n"
            "از این پس لحن پاسخ‌ها با همین حال‌وهوا ادامه دارد.",
        )

    # ---------------------------------------------------------------- متن به گفتار (/tts)
    async def cmd_tts(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """ساخت پیام صوتی از متن با مدل TTS محلی Piper."""
        chat = update.effective_chat
        if not context.args:
            await self._send_safe_message(
                update,
                "✍️ استفاده: `/tts سلام، حالت چطور است؟`\nمتن به‌صورت پیام صوتی ارسال می‌شود.",
            )
            return
        text = " ".join(context.args)
        try:
            audio_bytes = await synthesize_speech(
                text=text,
                voice=self.settings.tts_voice,
            )
        except AudioError as exc:
            await self._send_safe_message(update, f"🔇 {exc}")
            return
        except Exception:
            log.exception("ساخت گفتار (TTS) ناموفق بود.")
            await self._send_safe_message(
                update, "❌ ساخت گفتار ناموفق بود؛ بعداً دوباره تلاش کنید."
            )
            return

        is_group = chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
        try:
            await context.bot.send_voice(
                chat_id=chat.id,
                voice=InputFile(io.BytesIO(audio_bytes), filename="ircbot-tts.ogg"),
                reply_to_message_id=update.message.message_id if is_group else None,
            )
        except Exception:
            log.exception("ارسال پیام صوتی ناموفق بود.")
            await self._send_safe_message(update, "❌ ارسال پیام صوتی ناموفق بود.")

    # ---------------------------------------------------------------- پایگاه دانش (/recall)
    async def cmd_recall(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """جست‌وجوی معنایی در پایگاه دانش این چت + پاسخ مدل بر پایهٔ آن."""
        chat = update.effective_chat
        chat_id = chat.id
        if not context.args:
            await self._send_safe_message(
                update,
                "✍️ استفاده: `/recall در آن فایل چه گفته بود؟`\n"
                "اول یک فایل متنی برایم بفرست (خودکار ایندکس می‌شود)، بعد بپرس.",
            )
            return
        kb = self.knowledge.get(chat_id)
        if len(kb) == 0:
            await self._send_safe_message(
                update,
                "📭 پایگاه دانش این چت خالی است.\n"
                "یک فایل متنی بفرست تا ایندکس شود؛ بعد با `/recall` از آن بپرس.",
            )
            return
        query = " ".join(context.args)
        context_block = kb.format_context(query, k=self.settings.rag_top_k)
        is_group = chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
        user = update.effective_user
        await self._reply_to_text(
            update,
            context,
            chat_id,
            user.id if user else None,
            query,
            is_group,
            extra_context=context_block,
        )

    async def cmd_knowledge(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """نمایش وضعیت پایگاه دانش این چت (منابع و تعداد قطعه‌ها)."""
        chat_id = update.effective_chat.id
        kb = self.knowledge.get(chat_id)
        args = [a.lower() for a in (context.args or [])]

        if args and args[0] in ("clear", "پاک"):
            removed = kb.clear()
            await self._send_safe_message(update, f"🧹 پایگاه دانش پاک شد ({removed} قطعه حذف شد).")
            return
        if len(kb) == 0:
            await self._send_safe_message(
                update,
                "📭 هنوز سند ایندکس‌شده‌ای نداری.\n"
                "یک فایل متنی بفرست تا خودکار برای جست‌وجوی معنایی ایندکس شود.",
            )
            return
        lines = [f"📚 **پایگاه دانش** ({len(kb)} قطعه):", ""]
        lines.extend(f"• {src}" for src in kb.sources)
        lines.append("")
        lines.append("با `/recall پرسش` از آن بپرس؛ پاک‌سازی با `/knowledge clear`.")
        await self._send_safe_message(update, "\n".join(lines))

    # ---------------------------------------------------------------- مسابقهٔ دانش

    async def cmd_quiz(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """مسابقهٔ دانش: شروع، انتخاب دسته/طول، جدول امتیاز و توقف.

        منطق بازی در ``src.quiz`` است؛ این‌جا فقط نمایش تلگرام و تایمر مدیریت
        می‌شود. ``callback_data`` گزینه‌ها کوتاه است (``quiz:a:2``) و شناسهٔ دور
        ندارد؛ بنابراین دکمهٔ پرسشِ بسته‌شده خودکار «این پرسش بسته شده» می‌دهد
        و امتیاز تکراری هرگز ثبت نمی‌شود.
        """
        chat = update.effective_chat
        chat_id = chat.id
        args = context.args or []
        command = (args[0] or "").strip().lower() if args else "start"

        if command in ("stop", "end", "پایان", "توقف", "خروج"):
            match = self.quiz.stop_match(chat_id)
            await self._stop_quiz_timer(chat_id)
            self._quiz_state.pop(chat_id, None)
            if match is None:
                await self._send_safe_message(
                    update, "🤷 مسابقه‌ای در جریان نیست؛ برای شروع `/quiz` را بزنید."
                )
                return
            summary = self.quiz.match_summary(chat_id)
            await self._send_safe_message(
                update,
                "⏹ **مسابقهٔ دانش پایان یافت.**\n\n" + self._quiz_summary_text(summary),
            )
            return

        if command in ("top", "leaderboard", "جدول", "رتبه", "امتیاز"):
            await self._send_safe_message(update, self._quiz_leaderboard_text(chat_id))
            return

        if command in ("help", "راهنما"):
            await self._send_safe_message(update, self._quiz_help_text())
            return

        category: str | None = None
        length: int | None = None
        if command not in ("start", "new", "شروع", "جدید"):
            # می‌توان چند آرگومان داد: /quiz science 10  یا  /quiz 10
            for token in args:
                token = token.strip().lower()
                if token.isdigit():
                    length = max(1, min(QUIZ_MAX_LENGTH, int(token)))
                    continue
                resolved = normalize_category(token)
                if resolved is None:
                    await self._send_safe_message(
                        update,
                        "🤔 «"
                        + token
                        + "» را نه به‌عنوان دسته می‌شناسم نه عدد.\n\n"
                        + self._quiz_help_text(),
                    )
                    return
                category = resolved

        saved = self.quiz.leaderboard(chat_id, limit=1)
        current = self.quiz.current_round(chat_id)
        if current is not None and current.is_open:
            # مسابقهٔ قبلی هنوز باز است؛ بی‌صدا دور آن را می‌بندیم تا حالت
            # «دو دور هم‌زمان» پیش نیاید
            self.quiz.close_round(chat_id)
            await self._stop_quiz_timer(chat_id)

        round_ = self.quiz.start_match(chat_id, category=category, length=length)
        text = self._quiz_round_text(round_, prefix=self._quiz_start_prefix(category, saved))
        bot = update.get_bot()
        reply_to = (
            update.message.message_id
            if update.message is not None
            and chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
            else None
        )
        message = await self._send_quiz_bot_message(
            bot,
            chat_id,
            text,
            self._quiz_keyboard(round_),
            reply_to_message_id=reply_to,
        )
        self._quiz_state[chat_id] = {
            "round": round_,
            "message": message,
            "bot": bot,
            "text": text,
            "last_edit": 0.0,
            "reply_to": reply_to,
        }
        await self._start_quiz_timer(chat_id, round_)

    def _quiz_help_text(self) -> str:
        lines = [
            QUIZ_TITLE,
            "",
            "هر دور یک پرسش چهارگزینه‌ای دارد و زمان محدودی برای جواب هست:",
            "• پاسخ درست: **۱۰ امتیاز** + جایزهٔ سرعت + جایزهٔ زنجیرهٔ برد",
            "• هر بازیکن در هر پرسش فقط یک شانس دارد؛ گزینهٔ اشتباه یعنی تماشا!",
            "",
            "**دسته‌ها:**",
        ]
        for category in QUIZ_CATEGORIES.values():
            lines.append(f"• {category.icon} `{category.id}` — {category.name}")
        lines += [
            "",
            "**دستورها:**",
            "• `/quiz` — شروع مسابقهٔ عمومی",
            "• `/quiz science` — شروع در یک دسته",
            "• `/quiz 10` یا `/quiz science 10` — مسابقهٔ کوتاه/بلند",
            "• `/quiz top` — جدول امتیاز این چت",
            "• `/quiz stop` — پایان دادن به مسابقه",
        ]
        return "\n".join(lines)

    def _quiz_start_prefix(self, category: str | None, leaderboard: list[dict[str, Any]]) -> str:
        if category is None:
            header = "🚀 **مسابقهٔ عمومی دانش شروع شد!**"
        else:
            info = QUIZ_CATEGORIES[category]
            header = f"🚀 **مسابقهٔ {info.icon} {info.name} شروع شد!**"
        if leaderboard:
            top = leaderboard[0]
            header += (
                f"\n👑 مدافع عنوان: **{top['name']}** با {to_persian_digits(top['score'])} امتیاز"
            )
        return header + "\n\n"

    def _quiz_round_text(
        self,
        round_: QuizRound,
        *,
        prefix: str = "",
        remaining: float | None = None,
    ) -> str:
        """متن پیام یک دور؛ هم برای نمایش اولیه و هم برای ویرایش‌های تایمر."""
        info = QUIZ_CATEGORIES[round_.question.category]
        remaining = self.quiz.remaining_seconds(round_) if remaining is None else remaining
        lines = [
            f"{prefix}🧠 **پرسش {to_persian_digits(round_.number)} از {to_persian_digits(round_.total)}** · {info.icon} {info.name}",
            "",
            f"❓ **{round_.question.text}**",
            "",
        ]
        for index, option in enumerate(round_.options):
            lines.append(f"{QUIZ_OPTION_EMOJI[index]} {option}")
        lines.append("")
        if round_.is_open:
            lines.append(
                f"{self._quiz_time_bar(remaining)} ⏳ **{to_persian_digits(int(remaining))} ثانیه** — "
                "یکی از دکمه‌های زیر!"
            )
            lines.append("")
            lines.append("💡 هر نفر یک شانس دارد؛ هرچه سریع‌تر، امتیاز بیشتر.")
        else:
            lines.append(f"🔒 **زمان این پرسش تمام شد.** پاسخ درست: **{round_.correct_option}**")
            if round_.winner_name:
                lines.append(f"🏅 برندهٔ پرسش: **{round_.winner_name}**")
            lines.append(f"💡 {round_.question.explanation}")
        return "\n".join(lines)

    def _quiz_result_text(self, outcome: AnswerOutcome, remaining: float) -> str:
        """متن پس از پاسخ درست: برنده، ریز امتیازها و توضیح پاسخ."""
        lines = [
            random.choice(QUIZ_CORRECT_REPLIES).format(
                name=outcome.display_name, points=to_persian_digits(outcome.points)
            ),
        ]
        details = [f"⏱ سرعت: +{to_persian_digits(outcome.speed_bonus)}"]
        if outcome.streak_bonus:
            details.append(
                f"🔥 زنجیرهٔ {to_persian_digits(outcome.streak)} برد: +{to_persian_digits(outcome.streak_bonus)}"
            )
        details.append(f"🏅 امتیاز کل: {to_persian_digits(outcome.total_score)}")
        lines.append(" · ".join(details))
        lines += [
            "",
            f"✅ پاسخ درست: **{outcome.correct_text}**",
            f"💡 {outcome.explanation}",
            "",
            f"⏳ {to_persian_digits(max(0, int(remaining)))} ثانیه از این پرسش باقی بود؛ پرسش بعدی در راه است…",
        ]
        return "\n".join(lines)

    def _quiz_time_bar(self, remaining: float) -> str:
        """نوار زمانیِ ساده و خوانا برای تایمر زنده."""
        total = max(1.0, float(self.quiz.round_seconds))
        ratio = max(0.0, min(1.0, remaining / total))
        filled = int(round(ratio * 10))
        return "[" + "█" * filled + "░" * (10 - filled) + "]"

    def _quiz_leaderboard_text(self, chat_id: int, limit: int = 10) -> str:
        rows = self.quiz.leaderboard(chat_id, limit=limit)
        if not rows:
            return (
                "🏆 **جدول امتیاز مسابقه**\n\n"
                "هنوز امتیازی ثبت نشده است.\n"
                "با `/quiz` اولین مسابقه را شروع کنید!"
            )
        medals = ("🥇", "🥈", "🥉")
        lines = ["🏆 **جدول امتیاز مسابقه**", ""]
        for index, row in enumerate(rows, start=1):
            medal = medals[index - 1] if index <= len(medals) else f"{index}."
            lines.append(
                f"{medal} **{row['name']}** — {to_persian_digits(row['score'])} امتیاز"
                f"  ({to_persian_digits(row['correct'])} درست از "
                f"{to_persian_digits(row['answered'])})"
            )
        if rows[0]["best_streak"]:
            lines += [
                "",
                f"🔥 بهترین زنجیرهٔ برد: **{to_persian_digits(rows[0]['best_streak'])}** پشت سر هم",
            ]
        return "\n".join(lines)

    def _quiz_summary_text(self, summary: dict[str, Any] | None) -> str:
        if not summary:
            return "مسابقه‌ای برای جمع‌بندی وجود ندارد."
        players = summary["players"]
        lines = [
            "📊 **جمع‌بندی مسابقه** — "
            f"{to_persian_digits(summary['rounds_played'])} از "
            f"{to_persian_digits(summary['total'])} پرسش",
            "",
        ]
        if not players:
            lines.append("این مسابقه بدون پاسخ درست به پایان رسید! 😅")
        else:
            medals = ("🥇", "🥈", "🥉")
            for index, row in enumerate(players[:5], start=1):
                medal = medals[index - 1] if index <= len(medals) else f"{index}."
                lines.append(
                    f"{medal} **{row['name']}** — {to_persian_digits(row['points'])} امتیاز"
                    f"  ({to_persian_digits(row['correct'])} پاسخ درست)"
                )
        lines += ["", random.choice(QUIZ_END_FOOTERS)]
        return "\n".join(lines)

    def _quiz_keyboard(self, round_: QuizRound) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        for index, option in enumerate(round_.options):
            label = f"{QUIZ_OPTION_EMOJI[index]} {option}"
            rows.append([InlineKeyboardButton(label, callback_data=f"quiz:a:{index}")])
        rows.append(
            [
                InlineKeyboardButton("🏆 جدول امتیاز", callback_data="quiz_top"),
                InlineKeyboardButton("⏹ پایان", callback_data="quiz_stop"),
            ]
        )
        return InlineKeyboardMarkup(rows)

    def _quiz_closed_keyboard(self) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [[InlineKeyboardButton("⏹ پایان مسابقه", callback_data="quiz_stop")]]
        )

    async def _send_quiz_bot_message(
        self,
        bot: Any,
        chat_id: int,
        text: str,
        markup: InlineKeyboardMarkup | None = None,
        *,
        reply_to_message_id: int | None = None,
    ) -> Any | None:
        """ارسال پیام مسابقه با Markdown و بازگشت خودکار به متن ساده."""
        try:
            return await self._call_with_retry(
                bot.send_message,
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=markup,
                reply_to_message_id=reply_to_message_id,
                disable_web_page_preview=True,
            )
        except Exception as exc:
            log.warning("ارسال پیام مسابقه با Markdown ناموفق بود (%s)؛ متن ساده...", exc)
            fallback_reply = None if "reply" in str(exc).lower() else reply_to_message_id
            with contextlib.suppress(Exception):
                return await self._call_with_retry(
                    bot.send_message,
                    chat_id=chat_id,
                    text=text,
                    reply_markup=markup,
                    reply_to_message_id=fallback_reply,
                    disable_web_page_preview=True,
                )
            return None

    async def _start_quiz_timer(self, chat_id: int, round_: QuizRound) -> None:
        """تایمر زندهٔ دور: پیش‌نمایش را تازه می‌کند و در پایان دور را می‌بندد."""
        await self._stop_quiz_timer(chat_id)
        self._quiz_timers[chat_id] = asyncio.create_task(self._quiz_timer(chat_id, round_))

    async def _stop_quiz_timer(self, chat_id: int) -> None:
        """توقف تایمر چت؛ فراخوانی از داخل خودِ تایمر بی‌خطر است."""
        task = self._quiz_timers.pop(chat_id, None)
        if task is None or task.done():
            return
        # اگر همین تایمر در حال اجرا باشد، لغو/انتظار روی خود باعث خطا می‌شود
        with contextlib.suppress(RuntimeError):
            if task is asyncio.current_task():
                return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def _quiz_timer(self, chat_id: int, round_: QuizRound) -> None:
        """حلقهٔ تایمر؛ با ساعت خوابِ کوتاه تا ویرایش‌ها به پایان زمان نزدیک شوند."""
        try:
            while self.quiz.current_round(chat_id) is round_ and round_.is_open:
                remaining = self.quiz.remaining_seconds(round_)
                if remaining <= 0:
                    break
                await asyncio.sleep(min(QUIZ_TICK_SECONDS, remaining))
                if self.quiz.current_round(chat_id) is not round_ or round_.closed:
                    return
                if self.quiz.remaining_seconds(round_) <= 0:
                    break
                await self._refresh_quiz_message(chat_id, round_)
            await self._close_quiz_round(chat_id, round_)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - تایمر هرگز نباید هندلر را بشکند
            log.exception("تایمر مسابقهٔ دانش با خطای پیش‌بینی‌نشده متوقف شد.")

    async def _refresh_quiz_message(self, chat_id: int, round_: QuizRound) -> None:
        """ویرایش کم‌هزینهٔ متن دور برای تایمر؛ خطاها فقط لاگ می‌شوند."""
        state = self._quiz_state.get(chat_id)
        if not state or state.get("round") is not round_ or round_.closed:
            return
        message = state.get("message")
        bot = state.get("bot")
        if message is None or bot is None:
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        if now - float(state.get("last_edit", 0.0)) < QUIZ_MIN_REFRESH:
            return
        text = self._quiz_round_text(round_)
        if state.get("text") == text:
            return
        state["last_edit"] = now
        state["text"] = text
        delivered = await self._edit_message_safe(
            bot, chat_id, message.message_id, text, ParseMode.MARKDOWN
        )
        if not delivered:
            log.debug("ویرایش تایمر مسابقه در چت %s ممکن نبود.", chat_id)

    async def _close_quiz_round(self, chat_id: int, round_: QuizRound) -> None:
        """بستن دور با پایان زمان، نمایش پاسخ درست و رفتن به پرسش بعدی."""
        closed = self.quiz.close_round(chat_id)
        if closed is None:
            return  # پیش‌تر با پاسخ درست یا /quiz stop بسته شده است
        state = self._quiz_state.pop(chat_id, None)
        await self._stop_quiz_timer(chat_id)
        text = self._quiz_round_text(closed)
        bot = state.get("bot") if state else None
        message = state.get("message") if state else None
        if bot is None:
            return
        delivered = False
        if message is not None:
            delivered = await self._edit_message_safe(
                bot, chat_id, message.message_id, text, ParseMode.MARKDOWN
            )
        if not delivered:
            await self._send_quiz_bot_message(bot, chat_id, text, self._quiz_closed_keyboard())
        await self._quiz_advance(chat_id, bot)

    async def _quiz_advance(self, chat_id: int, bot: Any) -> None:
        """پرسش بعدی مسابقه یا جمع‌بندی پایانی را می‌فرستد."""
        next_round = self.quiz.next_question(chat_id)
        if next_round is None:
            summary = self.quiz.match_summary(chat_id)
            text = self._quiz_summary_text(summary)
            await self._send_quiz_bot_message(bot, chat_id, text, self._quiz_closed_keyboard())
            self._quiz_state.pop(chat_id, None)
            await self._stop_quiz_timer(chat_id)
            return
        text = self._quiz_round_text(next_round)
        message = await self._send_quiz_bot_message(
            bot, chat_id, text, self._quiz_keyboard(next_round)
        )
        self._quiz_state[chat_id] = {
            "round": next_round,
            "message": message,
            "bot": bot,
            "text": text,
            "last_edit": 0.0,
        }
        await self._start_quiz_timer(chat_id, next_round)

    async def _handle_quiz_callback(self, update: Update, data: str) -> None:
        """کلیک روی گزینهٔ مسابقه یا دکمه‌های جدول امتیاز / پایان."""
        query = update.callback_query
        chat_id = update.effective_chat.id
        user = update.effective_user
        user_id = user.id if user else None
        bot = query.get_bot()

        if data == "quiz_top":
            await query.answer()
            await self._send_quiz_bot_message(bot, chat_id, self._quiz_leaderboard_text(chat_id))
            return

        if data == "quiz_stop":
            await query.answer("⏹ مسابقه تمام شد.")
            match = self.quiz.stop_match(chat_id)
            self._quiz_state.pop(chat_id, None)
            await self._stop_quiz_timer(chat_id)
            if match is None:
                await self._send_quiz_bot_message(
                    bot, chat_id, "🤷 مسابقه‌ای در جریان نیست؛ با `/quiz` شروع کنید."
                )
                return
            summary = self.quiz.match_summary(chat_id)
            await self._send_quiz_bot_message(
                bot,
                chat_id,
                "⏹ **مسابقهٔ دانش پایان یافت.**\n\n" + self._quiz_summary_text(summary),
            )
            return

        if not data.startswith("quiz:a:"):
            return
        try:
            option_index = int(data.rsplit(":", 1)[1])
        except ValueError:
            await query.answer("گزینهٔ نامعتبر.", show_alert=True)
            return

        round_ = self.quiz.current_round(chat_id)
        if round_ is None or not round_.is_open:
            await query.answer("این پرسش بسته شده است؛ پرسش بعدی در راه است ⏳", show_alert=True)
            return
        if self.quiz.remaining_seconds(round_) <= 0:
            await query.answer("زمان این پرسش تمام شد ⏰", show_alert=True)
            await self._close_quiz_round(chat_id, round_)
            return

        display_name = (user.full_name or user.first_name or "بازیکن") if user else "بازیکن"
        outcome = self.quiz.answer(chat_id, user_id or 0, display_name, option_index)

        if outcome.kind == "locked":
            await query.answer(
                "شما در این پرسش جواب داده‌اید؛ تا پرسش بعدی صبر کنید 🙃",
                show_alert=True,
            )
            return
        if outcome.kind == "invalid_option":
            await query.answer("گزینهٔ نامعتبر.", show_alert=True)
            return
        if outcome.kind == "wrong":
            await query.answer(f"❌ اشتباه بود: {outcome.option_text}", show_alert=True)
            await self._send_quiz_bot_message(
                bot,
                chat_id,
                random.choice(QUIZ_WRONG_REPLIES).format(
                    name=outcome.display_name, choice=f"«{outcome.option_text}»"
                )
                + f"\n⏳ {to_persian_digits(int(self.quiz.remaining_seconds(round_)))} "
                "ثانیه باقی مانده!",
            )
            return
        if outcome.kind != "correct":
            await query.answer("مسابقه‌ای در جریان نیست؛ با /quiz شروع کنید.", show_alert=True)
            return

        # پاسخ درست: نمایش نتیجه، بستن دور و رفتن سراغ پرسش بعدی
        await query.answer("✅ درست بود! 🎉")
        remaining = self.quiz.remaining_seconds(round_)
        state = self._quiz_state.pop(chat_id, None)
        await self._stop_quiz_timer(chat_id)
        text = self._quiz_result_text(outcome, remaining)
        message = state.get("message") if state else None
        delivered = False
        if message is not None and state is not None:
            delivered = await self._edit_message_safe(
                state["bot"], chat_id, message.message_id, text, ParseMode.MARKDOWN
            )
        if not delivered:
            await self._send_quiz_bot_message(bot, chat_id, text)
        await self._react(update, random.choice(("🎉", "🔥", "👏")))
        await self._quiz_advance(chat_id, bot)

    # ---------------------------------------------------------------- پیام صوتی
    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """دریافت پیام صوتی، تبدیل به متن و پاسخ مدل دربارهٔ آن."""
        message = update.message
        voice = message.voice if message else None
        if not voice:
            return

        chat = update.effective_chat
        chat_id = chat.id
        is_group = chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
        if is_group and not self._group_message_is_addressed(update, context):
            return
        try:
            telegram_file = await context.bot.get_file(voice.file_id)
            raw = bytes(await telegram_file.download_as_bytearray())
        except Exception as exc:
            log.warning("دریافت پیام صوتی ناموفق بود: %s", exc)
            await self._send_safe_message(
                update, "❌ دریافت پیام صوتی ناموفق بود؛ دوباره تلاش کنید."
            )
            return

        try:
            text = await transcribe_audio(
                audio_bytes=raw,
                model=self.settings.stt_model,
            )
        except AudioError as exc:
            await self._send_safe_message(update, f"🎤 {exc}")
            return
        except Exception:
            log.exception("تبدیل گفتار به متن ناموفق بود.")
            await self._send_safe_message(
                update, "❌ تبدیل گفتار به متن ناموفق بود؛ بعداً دوباره تلاش کنید."
            )
            return

        user = update.effective_user
        await self._reply_to_text(
            update,
            context,
            chat_id,
            user.id if user else None,
            f"🎤 (پیام صوتیِ پیاده‌سازی‌شده): {text}",
            is_group,
            voice_reply=True,
        )

    # ---------------------------------------------------------------- دکمه‌های شیشه‌ای

    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query:
            return

        data = query.data or ""
        chat_id = update.effective_chat.id
        user = update.effective_user
        is_owner = self.access.is_owner(user.id if user else None)
        target_model: str | None = None

        # کلیک‌های مسابقهٔ دانش مسیر جدا دارند (منطق بازی + دکمه‌های شروع/جدول)
        if data.startswith("quiz"):
            if data == "quiz_start":
                # دکمهٔ «مسابقهٔ دانش» در /start معادل /quiz در همین چت است
                await query.answer()
                context.args = []
                await self.cmd_quiz(update, context)
                return
            if data == "quiz_help":
                await query.answer()
                context.args = ["help"]
                await self.cmd_quiz(update, context)
                return
            if data.startswith(("quiz:a:", "quiz_top", "quiz_stop")):
                await self._handle_quiz_callback(update, data)
                return

        # تغییر مدل از دکمه‌های شیشه‌ای هم فقط برای مالک مجاز است. اعتبارسنجی پیش از
        # answer انجام می‌شود تا به هر کلیک فقط یک پاسخ (با متن هشدار درست) برود
        if data.startswith("set_model:"):
            if not is_owner:
                await query.answer(OWNER_ONLY_MESSAGE, show_alert=True)
                return
            try:
                index = int(data.split(":", 1)[1])
            except ValueError:
                index = -1
            choices = self._model_choices.get(chat_id, [])
            if not 0 <= index < len(choices):
                await query.answer(
                    "فهرست مدل‌ها منقضی شده است؛ دوباره /model را بزنید.", show_alert=True
                )
                return
            target_model = choices[index]
        elif data == "reset_model_default" and not is_owner:
            await query.answer(OWNER_ONLY_MESSAGE, show_alert=True)
            return

        await query.answer()

        if data == "btn_new_chat":
            self.memory.clear(chat_id)
            await self._edit_callback_safe(
                query, "🧹 **حافظه گفتگو پاک شد.** آماده شروع یک موضوع تازه هستیم!"
            )
        elif data == "btn_personas":
            await self.cmd_persona(update, context)
        elif data == "btn_models":
            await self.cmd_model(update, context)
        elif data == "btn_stats":
            await self.cmd_history(update, context)
        elif data == "btn_help":
            await self.cmd_help(update, context)
        elif data.startswith("set_persona:"):
            pid = data.split(":", 1)[1]
            self.memory.set_persona(chat_id, pid)
            p = get_persona(pid)
            await self._edit_callback_safe(
                query,
                f"✅ **شخصیت با موفقیت تغییر کرد:**\n\n{p.icon} **{p.name}**\n_{p.description}_",
            )
        elif data.startswith("set_model:") and target_model is not None:
            self.memory.set_model(chat_id, target_model)
            await self._edit_callback_safe(
                query, f"✅ **مدل زبانی این گفتگو تغییر کرد به:**\n`{target_model}`"
            )
        elif data == "reset_model_default":
            self.memory.set_model(chat_id, None)
            await self._edit_callback_safe(
                query, f"🔄 مدل به پیش‌فرض سیستم بازگردانده شد:\n`{self.settings.model_name}`"
            )

    # ---------------------------------------------------------------- دریافت پیام و ارسال به LLM

    async def handle_text_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return

        chat = update.effective_chat
        chat_id = chat.id
        user = update.effective_user
        user_id = user.id if user else None
        # پیام‌های سایر ربات‌ها نادیده گرفته می‌شوند تا حلقهٔ پاسخ‌دهی بین ربات‌ها شکل نگیرد
        if getattr(user, "is_bot", False) is True:
            return
        raw_text = update.message.text.strip()
        if not raw_text:
            return

        is_group = chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
        bot_user = context.bot
        bot_username = bot_user.username or ""

        # در گروه فقط پیام خطاب‌شده به ربات (منشن یا ریپلای روی پیام ربات) پردازش شود.
        # پاسخ‌دادن به همهٔ پیام‌ها مزاحم گروه است و حافظهٔ مشترک چت را آلوده می‌کند.
        if is_group:
            is_reply_to_bot, has_mention = self._group_addressing(update, bot_username)
            if not (is_reply_to_bot or has_mention):
                return

            user_text = self._strip_bot_mention(raw_text, bot_username)
            if not user_text:
                # پیام فقط شامل منشن یا ریپلای به ربات بوده است
                if is_reply_to_bot:
                    user_text = "در مورد پیام بالا نظرت چیه؟"
                else:
                    await self._send_safe_message(
                        update,
                        random.choice(EMPTY_ADDRESS_REPLIES),
                        reply_to_message_id=update.message.message_id,
                    )
                    return
        else:
            user_text = raw_text

        await self._reply_to_text(update, context, chat_id, user_id, user_text, is_group)

    # ---------------------------------------------------------------- فایل و کنترل گفتگو

    def _group_addressing(self, update: Update, bot_username: str) -> tuple[bool, bool]:
        """آیا پیام ریپلای روی ربات است و آیا ربات منشن شده است؟ (برای گروه‌ها)"""
        message = update.message
        if message is None:
            return False, False

        bot_id = update.get_bot().id
        reply = message.reply_to_message
        is_reply_to_bot = bool(
            reply is not None and reply.from_user is not None and reply.from_user.id == bot_id
        )

        text = message.text or message.caption or ""
        has_mention = bool(
            bot_username and re.search(rf"@{re.escape(bot_username)}\b", text, re.IGNORECASE)
        )
        if not has_mention:
            bot_user = update.get_bot()
            for entity in message.entities or message.caption_entities or ():
                if (
                    entity.type == constants.MessageEntityType.TEXT_MENTION
                    and getattr(getattr(entity, "user", None), "id", None) == bot_user.id
                ):
                    has_mention = True
                    break
                if entity.type == constants.MessageEntityType.MENTION and bot_username:
                    # entity.offset در Bot API با UTF-16 شمرده می‌شود؛ regex بالا
                    # برای @username دقیق‌تر است، این شاخه فقط بررسیِ محافظتی است.
                    mention = text[entity.offset : entity.offset + entity.length]
                    if mention.lstrip("@").lower() == bot_username.lower():
                        has_mention = True
                        break
        return is_reply_to_bot, has_mention

    @staticmethod
    def _strip_bot_mention(text: str, bot_username: str) -> str:
        """حذف فقط منشن همین ربات؛ اشاره به ربات‌های دیگر دست‌نخورده می‌ماند."""
        if not bot_username:
            return text.strip()
        return re.sub(
            rf"@{re.escape(bot_username)}(?=$|[^\w])", "", text, flags=re.IGNORECASE
        ).strip()

    def _group_message_is_addressed(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> bool:
        """در گروه، پیام متنی/رسانه‌ای باید منشن یا ریپلای به خود ربات داشته باشد."""
        message = update.message
        if message is None:
            return False
        username = getattr(context.bot, "username", "") or ""
        is_reply, has_mention = self._group_addressing(update, username)
        return is_reply or has_mention

    def _reaction_for_message(
        self,
        text: str,
        stage: str,
        exclude: str | None = None,
        chat_id: int | None = None,
    ) -> str:
        """انتخاب ری‌اکشن متنوع؛ ری‌اکشن آغاز و پایان عمداً از دو مجموعه‌اند.

        ری‌اکشنی که دفعهٔ قبل در همان چت استفاده شد کنار گذاشته می‌شود تا کاربر
        هر بار ری‌اکشن تازه ببیند."""
        lowered = text.lower()
        if stage == "start":
            reactions = ["👀", "🤔", "💡", "😮"]
            if any(word in lowered for word in ("چرا", "چطور", "چیه", "چیست", "؟", "?")):
                reactions = ["🤔", "👀", "💡"]
        elif stage == "error":
            reactions = ["😕", "⚠️", "❌"]
        else:
            reactions = ["👍", "❤️", "🔥", "😂", "🎉", "🙏"]
            if any(word in lowered for word in ("ممنون", "مرسی", "متشکر", "thanks")):
                reactions = ["❤️", "🙏", "👍"]
            elif any(word in lowered for word in ("خنده", "جوک", "😂", "بامزه")):
                reactions = ["😂", "🎉", "🔥"]
        last = self._last_reaction.get(chat_id) if chat_id is not None else None
        choices = [emoji for emoji in reactions if emoji != exclude and emoji != last]
        if not choices:
            choices = [emoji for emoji in reactions if emoji != exclude] or list(reactions)
        picked = random.choice(choices)
        if chat_id is not None:
            self._last_reaction[chat_id] = picked
        return picked

    async def _reply_to_text(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        chat_id: int,
        user_id: int | None,
        user_text: str,
        is_group: bool,
        images: list[str] | None = None,
        extra_context: str | None = None,
        voice_reply: bool = False,
    ) -> None:
        """قفل چت و فرستادن متن (و در صورت وجود تصویر) به مدل."""
        # پیام‌های هم‌زمان یک چت پشت سر هم پردازش می‌شوند تا چند فراخوانی موازی مدل
        # ساخته نشود و ترتیب پرسش/پاسخ در حافظه به‌هم نریزد.
        # اگر هنگام رسیدن پیام، ربات مشغول پیام قبلی همان چت باشد، همان لحظه
        # شمارهٔ نوبت در صف را به کاربر می‌گوییم تا نداند پیامش گم شده است.
        lock = self._lock_for(chat_id)
        waited = False
        if lock.locked():
            waited = True
            position = self._queue_waiters.get(chat_id, 0) + 1
            self._queue_waiters[chat_id] = position
            message = update.message
            await self._send_safe_message(
                update,
                QUEUE_WAITING_MESSAGE.format(position=to_persian_digits(position)),
                reply_to_message_id=message.message_id if message is not None else None,
            )
        try:
            await lock.acquire()
        except BaseException:
            if waited:
                self._leave_queue(chat_id)
            raise
        if waited:
            # از این لحظه این پیام پردازش می‌شود، نه در صف منتظر است
            self._leave_queue(chat_id)
        try:
            # ری‌اکشن «دیدم!» به پیام کاربر؛ نشانهٔ زندهٔ شروع پردازش
            start_reaction = self._reaction_for_message(user_text, "start", chat_id=chat_id)
            await self._react(update, start_reaction)
            self.memory.add_user_message(chat_id, user_text)
            messages = self.memory.get_messages_for_llm(chat_id)
            if extra_context:
                # زمینهٔ بازیابی‌شده (RAG) به‌صورت پیام سیستمی می‌چسبد تا
                # در تاریخچهٔ ماندگار پیام‌ها تکرار نشود
                messages.insert(1, {"role": "system", "content": extra_context})
            active_model = self.memory.get_model(chat_id, self.settings.model_name)
            if images:
                # برای تصویر، مدل بیناییِ تنظیم‌شده اولویت دارد
                active_model = self.settings.vision_model or active_model
                self._attach_images(messages, images)
            await self._stream_reply(
                update=update,
                context=context,
                chat_id=chat_id,
                is_group=is_group,
                messages=messages,
                active_model=active_model,
                voice_reply=voice_reply,
            )
        finally:
            lock.release()

    @staticmethod
    def _attach_images(messages: list[dict[str, Any]], images: list[str]) -> None:
        """الصاق تصویرها (base64) به آخرین پیام کاربر به سبک اولاما (کلید images)."""
        for message in reversed(messages):
            if message.get("role") == "user":
                message["images"] = list(images)
                break

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """دریافت فایل متنی، استخراج متن و پاسخ دادن مدل دربارهٔ آن."""
        message = update.message
        document = message.document if message else None
        if not document:
            return

        chat = update.effective_chat
        chat_id = chat.id
        is_group = chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
        if is_group and not self._group_message_is_addressed(update, context):
            return
        name = document.file_name or "document.txt"
        if Path(name).suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
            await self._send_safe_message(
                update,
                "⚠️ فعلاً فقط فایل‌های متنی پشتیبانی می‌شوند "
                "(`.txt`, `.md`, `.py`, `.json`, `.csv`, `.log`, `.yaml`, `.html` و…).",
            )
            return
        if document.file_size and document.file_size > MAX_DOCUMENT_BYTES:
            await self._send_safe_message(update, "⚠️ حجم فایل بیش از ۵ مگابایت است.")
            return

        try:
            telegram_file = await context.bot.get_file(document.file_id)
            raw = bytes(await telegram_file.download_as_bytearray())
        except Exception as exc:
            log.warning("دریافت فایل «%s» ناموفق بود: %s", name, exc)
            await self._send_safe_message(update, "❌ دریافت فایل ناموفق بود؛ دوباره تلاش کنید.")
            return

        text = _decode_document(raw).strip()
        if not text:
            await self._send_safe_message(update, "⚠️ فایل خالی است.")
            return

        truncated = len(text) > self.settings.max_file_chars
        if truncated:
            text = text[: self.settings.max_file_chars]

        # ایندکس خودکار در پایگاه دانش RAG تا بعداً با /recall از آن پرسید
        if self.settings.rag_enabled:
            self.knowledge.get(chat_id).add_text(text, name)

        caption = self._strip_bot_mention(message.caption or "", context.bot.username or "")
        question = caption or "این فایل را تحلیل کن و نکات مهمش را بگو."
        file_block = f"📎 فایل «{name}»:\n```\n{text}\n```"
        if truncated:
            file_block += "\n(بخشی از فایل به‌خاطر طول زیاد ارسال شده است.)"

        user = update.effective_user
        await self._reply_to_text(
            update,
            context,
            chat_id,
            user.id if user else None,
            f"{file_block}\n\n{question}",
            is_group,
        )

    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """دریافت عکس، دانلود باکیفیت‌ترین نسخه و تحلیل آن با مدل بینایی."""
        message = update.message
        photos = message.photo if message else None
        if not photos:
            return

        chat = update.effective_chat
        chat_id = chat.id
        is_group = chat.type in (constants.ChatType.GROUP, constants.ChatType.SUPERGROUP)
        if is_group and not self._group_message_is_addressed(update, context):
            return
        # آخرین عکس فهرست، بزرگ‌ترین و باکیفیت‌ترین نسخهٔ است
        photo = photos[-1]
        if photo.file_size and photo.file_size > MAX_IMAGE_BYTES:
            await self._send_safe_message(update, "⚠️ حجم عکس بیش از ۱۰ مگابایت است.")
            return

        try:
            telegram_file = await context.bot.get_file(photo.file_id)
            raw = bytes(await telegram_file.download_as_bytearray())
        except Exception as exc:
            log.warning("دریافت عکس ناموفق بود: %s", exc)
            await self._send_safe_message(update, "❌ دریافت عکس ناموفق بود؛ دوباره تلاش کنید.")
            return

        image_b64 = base64.b64encode(raw).decode("ascii")
        caption = self._strip_bot_mention(message.caption or "", context.bot.username or "")
        question = caption or "این عکس را با دقت ببین و توصیفش کن و هر نکتهٔ جالبی در آن دیدی بگو."

        user = update.effective_user
        await self._reply_to_text(
            update,
            context,
            chat_id,
            user.id if user else None,
            question,
            is_group,
            images=[image_b64],
        )

    # ---------------------------------------------------------------- پاسخ جریانی (Streaming)

    async def _typing_loop(
        self, context: ContextTypes.DEFAULT_TYPE, chat_id: int, stop_event: asyncio.Event
    ) -> None:
        """ارسال مداوم وضعیت «در حال تایپ» تا پایان تولید پاسخ."""
        while not stop_event.is_set():
            try:
                await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except Exception:
                pass
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=4.0)
            except TimeoutError:
                pass

    async def _stream_reply(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        chat_id: int,
        is_group: bool,
        messages: list[dict[str, str]],
        active_model: str,
        voice_reply: bool = False,
    ) -> None:
        """دریافت پاسخ مدل به صورت تکه‌تکه و ویرایش تدریجی یک پیام پیش‌نمایش."""
        bot = update.get_bot()
        received: list[str] = []

        try:
            placeholder = await self._call_with_retry(
                bot.send_message,
                chat_id=chat_id,
                text=random.choice(THINKING_PLACEHOLDERS),
                reply_to_message_id=(update.message.message_id if is_group else None),
            )
        except Exception as exc:
            log.warning("ارسال پیام پیش‌نمایش استریم ناموفق بود: %s", exc)
            placeholder = None

        # آیا پاسخ دستیار (کامل یا ناقص) در حافظه ثبت شده است؟ تا در صورت خطا،
        # ثبت تکراری یا واگرد اشتباه روی تاریخچه انجام نشود
        turn_state = {"assistant_saved": False}

        reaction_text = (
            (update.message.text or update.message.caption or "")
            if update.message is not None
            else ""
        )

        async def fail(err_msg: str) -> None:
            await self._handle_stream_error(
                update, bot, chat_id, placeholder, is_group, received, err_msg
            )
            self._reconcile_failed_turn(chat_id, received, turn_state["assistant_saved"])
            await self._react(
                update, self._reaction_for_message(reaction_text, "error", chat_id=chat_id)
            )

        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(self._typing_loop(context, chat_id, stop_typing))

        try:
            loop = asyncio.get_running_loop()
            last_edit_at = 0.0
            last_preview = ""
            # آمار تولید (شمار توکن/مدت زمان) برای نمایش سرعت در پایان پاسخ
            stream_meta: dict[str, Any] = {}
            started_at = loop.time()

            # پیمایش جریان با نگهبان زمان (watchdog): پس از نخستین تکه، هر تکه باید
            # زودتر از stall_timeout برسد و کل تولید هم از total_timeout عبور نکند؛
            # در غیر این صورت جریان با خطای Timeout متوقف می‌شود تا چت هرگز روی
            # «در حال تایپ» نامحدود نماند و قفل گفتگو آزاد شود
            log.info(
                "شروع درخواست به مدل: chat=%s model=%s شمار پیام‌ها=%d مهلت نخستین تکه=%s ثانیه",
                chat_id,
                active_model,
                len(messages),
                self.settings.stream_first_token_timeout,
            )
            stream = stream_generate(
                host=self.settings.ollama_host,
                model=active_model,
                messages=messages,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                max_tokens=self.settings.max_tokens,
                num_ctx=self.settings.num_ctx,
                timeout=self.settings.llm_timeout,
                keep_alive=self.settings.ollama_keep_alive,
                meta=stream_meta,
                max_continuations=self.settings.stream_max_continuations,
            )
            stream_iter = stream.__aiter__()
            stall_timeout = float(self.settings.stream_stall_timeout)
            total_timeout = float(self.settings.stream_total_timeout)
            first_token_timeout = float(self.settings.stream_first_token_timeout)
            # پیش از نخستین تکه، نگهبان سکوت اعمال نمی‌شود: مدل ممکن است در حال
            # بارگذاری در رم باشد و مدت‌ها هیچ تکه‌ای نفرستد؛ به جای آن مهلت بلند
            # نخستین تکه اعمال می‌شود تا مدلِ بی‌خروجی کاربر را بی‌پاسخ نگذارد
            first_delta_seen = False
            try:
                while True:
                    if total_timeout > 0 and loop.time() - started_at >= total_timeout:
                        raise OllamaTimeoutError(
                            f"تولید پاسخ بیش از {int(total_timeout)} ثانیه طول کشید و برای "
                            f"محافظت از گفتگو متوقف شد. پاسخ‌های ناقص حفظ شده‌اند."
                        )
                    try:
                        if not first_delta_seen:
                            # انتظار برای نخستین تکه: سقف بلند بارگذاری مدل، و با
                            # احتساب سقف کل زمان اگر کوچک‌تر باشد
                            wait = first_token_timeout
                            if total_timeout > 0:
                                remaining = total_timeout - (loop.time() - started_at)
                                wait = remaining if wait <= 0 else min(wait, remaining)
                            if wait > 0:
                                delta = await asyncio.wait_for(
                                    stream_iter.__anext__(), timeout=wait
                                )
                            else:
                                # مهلت نخستین تکه خاموش است (STREAM_FIRST_TOKEN_TIMEOUT=0)
                                delta = await stream_iter.__anext__()
                        elif stall_timeout > 0:
                            delta = await asyncio.wait_for(
                                stream_iter.__anext__(), timeout=stall_timeout
                            )
                        else:
                            # نگهبان سکوت خاموش است (STREAM_STALL_TIMEOUT=0)
                            delta = await stream_iter.__anext__()
                    except StopAsyncIteration:
                        break
                    except TimeoutError as exc:
                        if not first_delta_seen:
                            raise OllamaTimeoutError(
                                f"مدل به مدت {int(first_token_timeout)} ثانیه پس از درخواست "
                                "هیچ تکه‌ای از پاسخ تحویل نداد؛ احتمالاً بارگذاری مدل تمام نشد "
                                "یا مدل پاسخ نمی‌دهد."
                            ) from exc
                        raise OllamaTimeoutError(
                            f"مدل به مدت {int(stall_timeout)} ثانیه هیچ تکه‌ای از پاسخ تحویل"
                            " نداد؛ جریان پاسخ متوقف شد."
                        ) from exc
                    if not first_delta_seen:
                        log.info(
                            "نخستین تکهٔ پاسخ از مدل رسید: chat=%s پس از %.1f ثانیه",
                            chat_id,
                            loop.time() - started_at,
                        )
                    first_delta_seen = True
                    received.append(delta)
                    if placeholder is None:
                        continue
                    now = loop.time()
                    if now - last_edit_at < self.STREAM_EDIT_INTERVAL:
                        continue
                    preview = strip_thinking_partial("".join(received))
                    # پیش‌نمایش نباید از سقف یک پیام عبور کند تا در پایان، متن نهایی
                    # دقیقاً جای همین پیام بنشیند و پیام اضافه‌ای برای کاربر ساخته نشود
                    if not preview or preview == last_preview or len(preview) > MAX_CHUNK_SIZE:
                        continue
                    last_edit_at = now
                    last_preview = preview
                    await self._edit_message_safe(bot, chat_id, placeholder.message_id, preview)
            finally:
                # بستن صریح تولیدکننده تا اتصال HTTP جریانِ نیمه‌باز باقی نماند
                with contextlib.suppress(Exception):
                    await stream.aclose()

            thinking, answer = extract_thinking("".join(received))
            # Markdown خراب یا زائد مدل (عنوان ته‌مانده، خطوط سفیدِ اضافه) قبل از
            # نمایش و ذخیره تمیز می‌شود تا پاسخ زیبا و یکدست بماند
            answer = tidy_markdown(answer)

            # ثبت پاسخ دستیار در حافظه
            self.memory.add_assistant_message(chat_id, answer)
            turn_state["assistant_saved"] = True

            # قالب‌بندی نهایی
            full_reply = format_response_with_thinking(
                answer=answer,
                thinking=thinking,
                show_thinking=self.settings.show_thinking,
            )

            # تلگرام اجازه ارسال پیام خالی را نمی‌دهد
            if not full_reply.strip():
                full_reply = "پاسخی از مدل دریافت نشد. لطفاً دوباره تلاش کنید."

            # امضای سرعت تولید: تعداد توکن بر ثانیه (از آمار خود موتور)
            if self.settings.show_speed_stats:
                tokens_per_sec = self._tokens_per_sec(stream_meta, loop.time() - started_at)
                if tokens_per_sec > 0:
                    full_reply += f"\n\n⚡ **حدود {tokens_per_sec:.1f} توکن بر ثانیه**"

            await self._finalize_reply(update, bot, chat_id, placeholder, is_group, full_reply)
            if voice_reply:
                # به پیام صوتی، پاسخ صوتی هم می‌فرستیم؛ خطای TTS نباید پاسخ متنی را خراب کند
                await self._send_voice_reply(
                    bot,
                    chat_id,
                    answer,
                    reply_to_message_id=(update.message.message_id if is_group else None),
                )
            await self._react(
                update,
                self._reaction_for_message(reaction_text, "success", chat_id=chat_id),
            )
            # خلاصه‌سازی خودکار تاریخچهٔ بلند (هرگز جریان پاسخ را نمی‌شکند)
            if self.settings.auto_summarize:
                await self._maybe_summarize(chat_id)

        except OllamaConnectionError as exc:
            err_msg = (
                "⚠️ **خطای ارتباط با سرور هوش مصنوعی (Ollama)**\n\n"
                f"{exc}\n\n"
                "💡 **راهکار:** لطفاً بررسی کنید سرویس اولاما روشن باشد (`ollama serve`)."
            )
            await fail(err_msg)

        except OllamaModelNotFoundError as exc:
            err_msg = (
                "⚠️ **مدل انتخاب‌شده یافت نشد**\n\n"
                f"{exc}\n\n"
                "💡 با دستور `/model` می‌توانید از میان مدل‌های نصب‌شده یکی را انتخاب کنید."
            )
            await fail(err_msg)

        except OllamaTimeoutError as exc:
            err_msg = (
                "⏳ **مهلت پاسخگویی مدل به پایان رسید**\n\n"
                f"{exc}\n\n"
                "💡 **راهکار:** مقدار `STREAM_STALL_TIMEOUT` یا `STREAM_FIRST_TOKEN_TIMEOUT`"
                " را در تنظیمات بزرگ‌تر بگذارید (یا صفر کنید تا بی‌مهلت شود)، یا از مدل سبک‌تر"
                " `huihui_ai/qwen3.5-abliterated:9b` استفاده کنید."
            )
            await fail(err_msg)

        except Exception as exc:
            log.exception("خطای پیش‌بینی‌نشده در پردازش پیام: %s", exc)
            # جزئیات خطای داخلی فقط در لاگ ثبت می‌شود و به کاربر نمایش داده نمی‌شود
            err_msg = (
                "❌ **متأسفانه در پردازش پاسخ خطای داخلی رخ داد.**\n\n"
                "لطفاً مجدداً تلاش کنید یا با دستور `/new` یک گفتگوی تازه آغاز نمایید."
            )
            await fail(err_msg)

        finally:
            stop_typing.set()
            # cancel task too: a hanging Telegram request must not keep handler/typing alive
            typing_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await typing_task

    async def _send_voice_reply(
        self,
        bot: Any,
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
    ) -> bool:
        """ساخت پیام صوتی از متن پاسخ و ارسالش؛ خطا فقط لاگ می‌شود."""
        spoken = _plain_text_for_speech(text)
        if not spoken:
            return False
        try:
            audio_bytes = await synthesize_speech(
                text=spoken,
                voice=self.settings.tts_voice,
            )
        except AudioError as exc:
            log.warning("ساخت پاسخ صوتی ناموفق بود: %s", exc)
            return False
        except Exception:
            log.exception("ساخت پاسخ صوتی ناموفق بود.")
            return False
        try:
            await self._call_with_retry(
                bot.send_voice,
                chat_id=chat_id,
                voice=InputFile(io.BytesIO(audio_bytes), filename="ircbot-reply.ogg"),
                reply_to_message_id=reply_to_message_id,
            )
        except Exception:
            log.exception("ارسال پاسخ صوتی ناموفق بود.")
            return False
        return True

    async def _finalize_reply(
        self,
        update: Update,
        bot: Any,
        chat_id: int,
        placeholder: Any | None,
        is_group: bool,
        text: str,
    ) -> None:
        """نشاندن متن نهایی روی پیام پیش‌نمایش و ارسال بخش‌های باقی‌مانده."""
        chunks = split_message(text)

        if placeholder is None:
            reply_to_id = update.message.message_id if is_group else None
            for idx, chunk in enumerate(chunks):
                await self._send_safe_message(
                    update,
                    chunk,
                    reply_to_message_id=(reply_to_id if idx == 0 else None),
                )
            return

        delivered = await self._edit_message_safe(
            bot, chat_id, placeholder.message_id, chunks[0], ParseMode.MARKDOWN
        )
        if not delivered:
            # تضمین تحویل: اگر ویرایش پیام پیش‌نمایش شکست بخورد (محدودیت نرخ،
            # خطای شبکه و…) متن نهایی به‌صورت پیام جدید ارسال می‌شود تا کاربر
            # هرگز روی «در حال فکر کردن…» بلاتکلیف نماند. پیام پیش‌نمایش قدیمی
            # (که متن ناقص در آن مانده) حذف می‌شود تا پیام نصفه‌ونیمه باقی نماند
            log.warning("ویرایش پاسخ نهایی ناموفق بود؛ ارسال به‌صورت پیام جدید.")
            await self._send_safe_message(
                update,
                chunks[0],
                reply_to_message_id=(update.message.message_id if is_group else None),
            )
            with contextlib.suppress(Exception):
                await bot.delete_message(chat_id=chat_id, message_id=placeholder.message_id)
        for chunk in chunks[1:]:
            await self._send_safe_message(update, chunk)

    async def _handle_stream_error(
        self,
        update: Update,
        bot: Any,
        chat_id: int,
        placeholder: Any | None,
        is_group: bool,
        received: list[str],
        err_msg: str,
    ) -> None:
        """نمایش خطا؛ اگر بخشی از پاسخ تولید شده باشد، همان متن ناقص حفظ می‌شود."""
        err_msg = err_msg[:MAX_CHUNK_SIZE]  # پیام خطای بسیار طولانی نباید ویرایش را بشکند
        partial = tidy_markdown(strip_thinking_partial("".join(received)))
        if partial:
            await self._finalize_reply(
                update,
                bot,
                chat_id,
                placeholder,
                is_group,
                f"{partial}\n\n⚠️ **پاسخ ناقص ماند:** {err_msg}",
            )
            return

        if placeholder is not None:
            delivered = await self._edit_message_safe(
                bot, chat_id, placeholder.message_id, err_msg, ParseMode.MARKDOWN
            )
            if not delivered:
                # همان منطق تضمین تحویل: خطا باید حتی با شکست ویرایش به کاربر برسد
                await self._send_safe_message(update, err_msg)
                # پیام پیش‌نمایش قدیمی را حذف کن تا متن ناقص باقی نماند
                with contextlib.suppress(Exception):
                    await bot.delete_message(chat_id=chat_id, message_id=placeholder.message_id)
        else:
            await self._send_safe_message(update, err_msg)

    async def _react(self, update: Update, emoji: str) -> None:
        """واکنش احساسی به پیام کاربر (👀 شروع، ✅ پایان، ❌ خطا).

        خطاها هرگز پردازش را متوقف نمی‌کنند؛ برخی گروه‌ها یا نسخه‌های قدیمی
        Bot API ری‌اکشن را نمی‌پذیرند و بی‌صدا نادیده گرفته می‌شوند.
        """
        message = update.effective_message
        if message is None:
            return
        # اگر تلگرام ری‌اکشن اول را نپذیرد (محدودیت چت یا خطای گذرا)، با ری‌اکشن
        # جایگزین دوباره تلاش می‌کنیم تا کاربر همیشه یک ری‌اکشن ببیند
        candidates = [emoji] + [e for e in ("👍", "🔥", "❤️", "😂", "👀") if e != emoji]
        last_error: Exception | None = None
        for index, candidate in enumerate(candidates[:3]):
            try:
                await update.get_bot().set_message_reaction(
                    chat_id=message.chat_id,
                    message_id=message.message_id,
                    reaction=[candidate],
                )
                return
            except Exception as exc:  # noqa: BLE001 - ری‌اکشن هرگز پردازش را نمی‌شکند
                last_error = exc
                if index == 0:
                    log.warning(
                        "اعمال ری‌اکشن %s ممکن نبود: %s — تلاش با ری‌اکشن جایگزین",
                        emoji,
                        exc,
                    )
                    await asyncio.sleep(0.3)
        log.debug("ری‌اکشن روی پیام اعمال نشد: %s", last_error)

    @staticmethod
    def _tokens_per_sec(stream_meta: dict[str, Any], elapsed: float) -> float:
        """سرعت تولید توکن از آمار جریان؛ اگر آمار نبود از زمان سپری‌شده تخمین بزن."""
        eval_count = stream_meta.get("eval_count")
        if not isinstance(eval_count, int) or eval_count <= 0:
            return 0.0
        eval_duration = stream_meta.get("eval_duration")
        if isinstance(eval_duration, int) and eval_duration > 0:
            return eval_count / (eval_duration / 1_000_000_000)
        if elapsed > 0:
            return eval_count / elapsed
        return 0.0

    async def _maybe_summarize(self, chat_id: int) -> None:
        """خلاصه‌سازی خودکار تاریخچهٔ بلند؛ خطاها هرگز جریان پاسخ را نمی‌شکنند."""
        try:

            async def _llm_summarize(transcript: str) -> str:
                return await llm_summarize_with(
                    transcript,
                    host=self.settings.ollama_host,
                    model=self.memory.get_model(chat_id, self.settings.model_name),
                    timeout=self.settings.llm_timeout,
                )

            await summarize_conversation(
                self.memory,
                chat_id,
                threshold=self.settings.summarize_threshold,
                keep_recent=self.settings.summarize_keep_recent,
                llm_summarize=_llm_summarize,
            )
        except Exception as exc:  # noqa: BLE001 - خلاصه‌سازی نباید پیام را خراب کند
            log.debug("خلاصه‌سازی خودکار ممکن نبود (نادیده گرفته شد): %s", exc)

    def _reconcile_failed_turn(
        self, chat_id: int, received: list[str], assistant_saved: bool
    ) -> None:
        """هم‌سو کردن حافظه با آنچه کاربر واقعاً دید، پس از خطای مدل.

        اگر بخشی از پاسخ تولید و نمایش داده شده باشد، همان به عنوان پیام دستیار
        ثبت می‌شود تا زمینهٔ گفتگو ادامه پیدا کند؛ در غیر این صورت پرسشِ بی‌پاسخ
        از تاریخچه حذف می‌شود تا نوبت بعدی با پیام معلقِ بدون پاسخ ارسال نشود.
        """
        if assistant_saved:
            return
        partial = tidy_markdown(strip_thinking_partial("".join(received)))
        if partial:
            self.memory.add_assistant_message(chat_id, partial)
        else:
            self.memory.pop_last_user_message(chat_id)

    # ---------------------------------------------------------------- ابزارهای کمکی ارسال پیام

    async def _edit_callback_safe(self, query: Any, text: str) -> None:
        """ویرایش امن پیام دکمه شیشه‌ای (با Markdown و بازگشت خودکار به متن ساده)."""
        if query.message is None:
            return
        await self._edit_message_safe(
            query.get_bot(),
            query.message.chat_id,
            query.message.message_id,
            text,
            ParseMode.MARKDOWN,
        )

    async def _edit_message_safe(
        self,
        bot: Any,
        chat_id: int,
        message_id: int,
        text: str,
        parse_mode: str | None = None,
    ) -> bool:
        """ویرایش پیام با شناسه آن؛ اگر Markdown نامعتبر باشد به متن ساده برمی‌گردد.

        ``True`` یعنی متن قطعاً روی پیام نشسته (ویرایش موفق یا «تغییر نکرده»)؛
        ``False`` یعنی هیچ متنی به کاربر نمایش داده نشده و فراخوان باید متن را
        به‌صورت پیام جدید بفرستد تا کاربر روی پیام «در حال فکر کردن» نماند.
        """
        try:
            await self._call_with_retry(
                bot.edit_message_text,
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
            )
            return True
        except BadRequest as exc:
            if "not modified" in str(exc).lower():
                return True
            if parse_mode is not None:
                log.warning("ویرایش پیام با Markdown ناموفق بود (%s)، تلاش با متن ساده...", exc)
                return await self._edit_message_safe(bot, chat_id, message_id, text, None)
            log.error("ویرایش پیام %s ناموفق بود: %s", message_id, exc)
            return False
        except Exception as exc:
            log.error("خطا در ویرایش پیام: %s", exc)
            return False

    async def _send_safe_message(
        self,
        update: Update,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        reply_to_message_id: int | None = None,
    ) -> None:
        """
        ارسال امن پیام با تلاش اولیه با فرمت Markdown و در صورت بروز خطا با متن ساده.
        این روش مانع از شکست ارسال به خاطر کاراکترهای خاص تلگرام می‌شود.
        """
        chat_id = update.effective_chat.id
        bot = update.get_bot()

        try:
            await self._call_with_retry(
                bot.send_message,
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=reply_markup,
                reply_to_message_id=reply_to_message_id,
                disable_web_page_preview=True,
            )
        except BadRequest as e:
            log.warning("ارسال با Markdown با شکست مواجه شد (%s)، تلاش با متن ساده...", e)
            # اگر پیام مرجعِ ریپلای حذف شده باشد، ارسال با همان ریپلای هم شکست می‌خورد؛
            # در این حالت بدون ریپلای می‌فرستیم تا پاسخ هرگز گم نشود
            fallback_reply_to = None if "reply" in str(e).lower() else reply_to_message_id
            try:
                await self._call_with_retry(
                    bot.send_message,
                    chat_id=chat_id,
                    text=text,
                    parse_mode=None,
                    reply_markup=reply_markup,
                    reply_to_message_id=fallback_reply_to,
                    disable_web_page_preview=True,
                )
            except Exception as final_e:
                log.error("ارسال پیام به چت %s ناموفق بود: %s", chat_id, final_e)
        except Exception as exc:
            log.error("خطا در ارسال پیام: %s", exc)
