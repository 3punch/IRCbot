#!/bin/sh
# ورودی امن کانتینر: اگر کانتینر با root شروع شد، مالکیت پوشه‌های داده را به
# کاربر برنامه می‌دهد و سپس با setpriv بدون دسترسی root اجرا می‌کند. این کار
# والیوم‌های bind قدیمی (مثل ./.state) را هم بدون نیاز به chown دستی نگه می‌دارد.
set -eu

if [ "$(id -u)" = "0" ]; then
  mkdir -p "${STATE_DIR:-/app/.state}" "${AUDIO_CACHE_DIR:-/app/.cache/ircbot}"
  chown -R 10001:10001 "${STATE_DIR:-/app/.state}" "${AUDIO_CACHE_DIR:-/app/.cache/ircbot}" 2>/dev/null || true
  exec setpriv --reuid=10001 --regid=10001 --clear-groups "$@"
fi

exec "$@"
