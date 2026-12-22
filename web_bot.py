"""نقطه ورود داشبورد وب IRCbot (چت مرورگری + مدیریت نشست‌ها).

اجرا:
    python web_bot.py
    python web_bot.py --port 9000
یا:
    make web
"""

from __future__ import annotations

import argparse

import uvicorn

from src.audio import configure_cache_dir
from src.config import get_settings
from src.logging_config import setup_logging
from src.memory import MemoryManager
from src.webapp import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="داشبورد وب IRCbot")
    parser.add_argument("--host", default=None, help="آدرس اتصال (پیش‌فرض از WEB_HOST)")
    parser.add_argument("--port", type=int, default=None, help="پورت (پیش‌فرض از WEB_PORT)")
    args = parser.parse_args()

    settings = get_settings()
    logger = setup_logging(settings.log_level)
    configure_cache_dir(settings.audio_cache_dir)

    host = args.host or settings.web_host
    port = args.port or settings.web_port

    memory = MemoryManager(
        state_dir=settings.state_dir,
        max_turns=settings.max_history_turns,
        max_saved_sessions=settings.max_saved_sessions,
        default_persona=settings.default_persona,
    )

    app = create_app(settings, memory)

    logger.info("=" * 60)
    logger.info("🌐 در حال راه‌اندازی داشبورد وب IRCbot...")
    logger.info("🔹 آدرس: http://%s:%d", host, port)
    logger.info("🔹 مدل: %s", settings.model_name)
    logger.info("🔹 اولاما: %s", settings.ollama_host)
    if not settings.web_token:
        logger.info("🔓 هشدار: WEB_TOKEN تنظیم نشده — داشبورد برای همه باز است!")
    logger.info("=" * 60)

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
