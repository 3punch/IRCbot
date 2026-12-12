#!/usr/bin/env bash
# ==============================================================================
# اسکریپت سرپرست اجرای ۲۴/۷ ربات تلگرام داخل GitHub Actions
#
# ۱) اجرای خودکار و پیوسته ربات؛ در صورت کرش بلافاصله دوباره بالا می‌آید.
# ناظر:
# - مهلت واقعی را از زمان شروع جاب (JOB_START_EPOCH، ثبت‌شده در اولین قدم)
#   با JOB_TIMEOUT_MINUTES حساب می‌کند؛ پس هر setup ـی — حتی دانلود مدل در
#   ۴۰ دقیقه — نمی‌تواند جاب را از timeout-minutes گیت‌هاب رد کند و کشته شود.
#   JOB_TIMEOUT_MINUTES ده دقیقه زیر timeout-minutes یامل (۳۵۰) است (۳۴۰):
#   این حاشیه امن برای خروج تمیز ناظر و خاموش‌شدن جاری است، نه پایان کار در
#   همان دقیقه ۳۵۰. پیام‌های صف تلگرام بین دو Job حدود ۲۰ دقیقه می‌مانند
#   (پایان ۳۴۰، کرون بعدی ۳۶۰) که با نگهبان سن پیام (۹۰ دقیقه) پوشیده است.
# - BOT_JOB_MINUTES فقط سقف پشتیبان عمر ناظر است (از شروع خودش) تا اگر زمان
#   شروع جاب در دسترس نبود، باز هم بیرون ۳۴۰ دقیقه بایستد.
# - BOT_RUN_MINUTES سقف هر اجرای تکیِ ربات است و از BOT_JOB_MINUTES بزرگ‌تر نیست.
# ۳) در صورت دریافت کامیت جدید روی main، ربات فوراً خارج می‌شود تا نسخه جدید
#    با تغییرات تازه بالا بیاید.
# ==============================================================================

set -u

BOT_RUN_MINUTES="${BOT_RUN_MINUTES:-315}"
BOT_JOB_MINUTES="${BOT_JOB_MINUTES:-325}"
# سقف خارجی جاب (دقیقه) و زمان شروع واقعی جاب (epoch ثانیه)؛ هر دو از YAML می‌آیند.
# JOB_TIMEOUT_MINUTES ده دقیقه زیر timeout-minutes یامل (۳۵۰) است تا ناظر
# پیش از رد شدن جاب فرصت خروج تمیز داشته باشد.
# اگر JOB_START_EPOCH نباشد/خراب باشد، مهلت از BOT_JOB_MINUTES از شروع همین ناظر حساب می‌شود.
JOB_TIMEOUT_MINUTES="${JOB_TIMEOUT_MINUTES:-340}"
JOB_START_EPOCH="${JOB_START_EPOCH:-}"
CHECK_UPDATES="${CHECK_UPDATES:-1}"

case "$JOB_START_EPOCH" in
  ''|*[!0-9]*) job_deadline=$(( $(date +%s) + BOT_JOB_MINUTES * 60 )) ;;
  *) job_deadline=$(( JOB_START_EPOCH + JOB_TIMEOUT_MINUTES * 60 )) ;;
esac
attempt=0
backoff=5

log() { printf '%s [supervisor] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

remote_changed() {
  [ "$CHECK_UPDATES" = "1" ] || return 1
  [ -n "${GITHUB_SHA:-}" ] || return 1
  [ "${GITHUB_REF_NAME:-}" = "main" ] || return 1
  local remote
  remote=$(timeout 30 git ls-remote origin refs/heads/main 2>/dev/null | cut -f1)
  [ -n "$remote" ] && [ "$remote" != "$GITHUB_SHA" ]
}

while :; do
  now=$(date +%s)
  remaining=$(( job_deadline - now ))
  if [ "$remaining" -lt 120 ]; then
    log "سهمیه‌ی زمانی این Job به پایان رسید؛ خروج تمیز جهت تحویل به اجرای بعدی."
    exit 0
  fi

  run_minutes=$(( remaining / 60 ))
  [ "$run_minutes" -gt "$BOT_RUN_MINUTES" ] && run_minutes=$BOT_RUN_MINUTES

  if remote_changed; then
    log "کامیت جدید روی شاخه main شناسایی شد؛ خروج تمیز برای اعمال نسخه جدید."
    exit 0
  fi

  attempt=$(( attempt + 1 ))
  log "شروع تلاش #$attempt — ربات به مدت $run_minutes دقیقه اجرا می‌شود."

  RUN_DURATION_MINUTES="$run_minutes" python bot.py
  code=$?

  if [ "$code" -eq 0 ]; then
    log "ربات به صورت تمیز خارج شد (کد ۰)."
    if [ $(( $(date +%s) + 120 )) -ge "$job_deadline" ]; then
      log "پایان بازه زمانی Job؛ خروج موفق."
      exit 0
    fi
    sleep 2
    continue
  fi

  log "ربات با کد $code خارج شد؛ تلاش مجدد بعد از $backoff ثانیه..."
  sleep "$backoff"
  backoff=$(( backoff * 2 ))
  [ "$backoff" -gt 120 ] && backoff=120
done
