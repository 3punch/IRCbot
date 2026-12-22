"""
نقطه ورود اصلی ربات تلگرام هوش مصنوعی با مدل محلی (Ollama).
اجرا:
    python bot.py
یا:
    make run
"""

import sys

from telegram.error import InvalidToken

from src.audio import configure_cache_dir
from src.config import get_settings
from src.logging_config import setup_logging
from src.memory import MemoryManager
from src.telegram_bot import TelegramLLMBot


def main() -> None:
    settings = get_settings()
    logger = setup_logging(settings.log_level)
    configure_cache_dir(settings.audio_cache_dir)

    logger.info("=" * 60)
    logger.info("🚀 در حال راه‌اندازی ربات تلگرام هوش مصنوعی...")
    logger.info("🔹 آدرس Ollama: %s", settings.ollama_host)
    logger.info("🔹 مدل پیش‌فرض: %s", settings.model_name)
    logger.info("🔹 سقف توکن‌ها: %d", settings.max_tokens)
    logger.info("🔹 پنجره کانتکست: %d", settings.num_ctx)
    logger.info("=" * 60)

    # بررسی توکن ربات تلگرام
    if not settings.telegram_bot_token:
        logger.error(
            "❌ توکن ربات تلگرام تنظیم نشده است!\n"
            "لطفاً فایل .env را ایجاد کرده و TELEGRAM_BOT_TOKEN را در آن قرار دهید.\n"
            "برای نمونه به .env.example مراجعه فرمایید."
        )
        sys.exit(1)

    # راه‌اندازی انبار حافظه
    memory = MemoryManager(
        state_dir=settings.state_dir,
        max_turns=settings.max_history_turns,
        max_saved_sessions=settings.max_saved_sessions,
        default_persona=settings.default_persona,
    )

    # ساخت و اجرای بات تلگرام
    bot_service = TelegramLLMBot(settings=settings, memory=memory)
    app = bot_service.build_application()

    logger.info("🟢 ربات تلگرام با موفقیت فعال شد و در حال دریافت پیام‌ها است...")
    try:
        # drop_pending_updates=False: پیام‌هایی که حین تعویض Job بین دو ران می‌رسند
        # در صف تلگرام می‌مانند و ران بعدی آن‌ها را می‌گیرد؛ قبلاً با True دور
        # ریخته می‌شدند و کاربر فکر می‌کرد ربات هرزگاهی جواب نمی‌دهد.
        # پیام‌های صف با نگهبان سن (MAX_UPDATE_AGE_SECONDS، پیش‌فرض ۸۶۴۰۰
        # ثانیه = ۲۴ ساعت) در _drop_stale_update بررسی می‌شوند. تلگرام خودش
        # آپدیت‌ها را بیشتر از ۲۴ ساعت نگه نمی‌دارد، پس این سقف یعنی هر پیامی که
        # به ربات برسد جواب می‌گیرد. سقف قبلی (۹۰ دقیقه) پیام‌های دورهٔ آفلاین
        # بودن را بی‌صدا دور می‌ریخت و کاربر فکر می‌کرد ربات جواب نمی‌دهد;
        # ۰ بگذارید تا نگهبان کاملاً خاموش شود.
        app.run_polling(drop_pending_updates=False)
    except InvalidToken:
        # بدون این گرفتن، کاربر فقط یک Traceback بلند می‌دید
        logger.error(
            "❌ توکن ربات تلگرام نامعتبر یا لغو شده است!\n"
            "توکن صحیح را از @BotFather گرفته و در TELEGRAM_BOT_TOKEN قرار دهید."
        )
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("⏹ توقف ربات توسط کاربر درخواست شد؛ خداحافظ!")


if __name__ == "__main__":
    main()
