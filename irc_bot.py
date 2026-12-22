"""
نقطه ورود کلاینت IRC برای چت با مدل هوش مصنوعی در سرورهای IRC.
اجرا:
    python irc_bot.py
"""

import asyncio
import signal

from src.audio import configure_cache_dir
from src.config import get_settings
from src.irc_client import IRCClient
from src.logging_config import setup_logging
from src.memory import MemoryManager


def _install_signal_handlers(loop: asyncio.AbstractEventLoop, client: IRCClient) -> None:
    """خروج تمیز با Ctrl+C یا docker stop به جای قطع ناگهانی سوکت.

    در ویندوز add_signal_handler در دسترس نیست؛ آنجا همان رفتار پیش‌فرض
    (KeyboardInterrupt) حفظ می‌شود.
    """
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(client.close()))
        except (NotImplementedError, RuntimeError):
            pass


async def main_async() -> None:
    settings = get_settings()
    logger = setup_logging(settings.log_level)
    configure_cache_dir(settings.audio_cache_dir)

    if not settings.irc_enabled:
        logger.warning(
            "کلاینت IRC غیرفعال است (IRC_ENABLED=false)؛ "
            "برای اجرا آن را در فایل .env روی true بگذارید."
        )
        return

    logger.info("=" * 60)
    logger.info("🚀 در حال راه‌اندازی کلاینت IRC برای چت با LLM...")
    logger.info(
        "🔹 سرور: %s:%d%s",
        settings.irc_server,
        settings.irc_port,
        " (TLS)" if settings.irc_use_tls else "",
    )
    logger.info("🔹 کانال: %s", settings.irc_channel)
    logger.info("🔹 نام مستعار: %s", settings.irc_nickname)
    logger.info("=" * 60)

    memory = MemoryManager(
        state_dir=settings.state_dir,
        max_turns=settings.max_history_turns,
        max_saved_sessions=settings.max_saved_sessions,
        default_persona=settings.default_persona,
    )

    client = IRCClient(settings=settings, memory=memory)
    _install_signal_handlers(asyncio.get_running_loop(), client)
    try:
        await client.connect_and_run()
    except KeyboardInterrupt:
        logger.info("در حال متوقف‌سازی کلاینت IRC...")
        await client.close()
    logger.info("کلاینت IRC متوقف شد.")


def main() -> None:
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
