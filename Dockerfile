FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUDIO_CACHE_DIR=/app/.cache/ircbot

WORKDIR /app

# نصب ابزارهای پایه سیستم
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# کپی و نصب وابستگی‌ها
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# کپی کد سورس پروژه
COPY src ./src
COPY web ./web
COPY scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY bot.py web_bot.py irc_bot.py ./
COPY pyproject.toml README.md .env.example ./

# کاربر غیر-root برای اجرای امن؛ پوشه‌های وضعیت و کش مدل صوتی قابل نوشتن
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/.state /app/.cache/ircbot \
    && chmod +x /usr/local/bin/docker-entrypoint.sh \
    && chown -R appuser:appuser /app/.state /app/.cache/ircbot

ENV HOME=/home/appuser \
    LOG_LEVEL="INFO"
EXPOSE 8080

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "bot.py"]
