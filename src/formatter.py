"""
قالب‌بندی پیام‌ها، تقسیم پیام‌های طولانی بر اساس محدودیت تلگرام و حفظ بلوک‌های کد.
"""

from __future__ import annotations

import re

# سقف ایمن کاراکترهای تلگرام (سقف تلگرام ۴۰۹۶ است، ما ۳۹۰۰ می‌گذاریم تا جا برای کاراکترهای اضافی باشد)
MAX_CHUNK_SIZE = 3900

# سقف طول برچسب زبان بلوک کد (```python). یک برچسب بی‌حد ممکن است خودِ خط fence را
# از سقف پیام بلندتر کند و بخش نهایی را بشکند؛ بنابراین کوتاه می‌شود.
MAX_CODE_FENCE_LANG = 24

# عنوانِ بدون متن (مثل «##» ته‌ماندهٔ تولید ناقص) و خطوط فقط‌سفید
_HEADING_ONLY_RE = re.compile(r"^ {0,3}#{1,6}\s*$")
_BLANK_LINE_RE = re.compile(r"^\s*$")


def tidy_markdown(text: str) -> str:
    """تمیزکاری محافظه‌کارانهٔ Markdown خروجی مدل؛ محتوای بلوک‌های کد دست‌نخورده.

    - عنوان‌های بدون متن (مثل ``##`` ته پاسخ یا وسط متن) حذف می‌شوند
    - خطوط فقط‌سفیدِ پشت‌سرهم به یک خط سفید جمع می‌شوند
    - فاصلهٔ انتهای خطوطِ بیرون از بلوک کد گرفته می‌شود
    - خطوط سفیدِ پایان متن حذف می‌شوند
    """
    if not text:
        return text

    out: list[str] = []
    in_code_block = False
    blank_run = 0
    for line in text.split("\n"):
        stripped = line.strip()

        if stripped.startswith("```"):
            # خط حصار (fence) است؛ وضعیت بلوک کد عوض می‌شود و خودِ خط حفظ می‌شود
            in_code_block = not in_code_block
            out.append(line.rstrip())
            blank_run = 0
            continue

        if in_code_block:
            # داخل بلوک کد هیچ تغییری داده نمی‌شود (حتی خطوط سفید یا ##)
            out.append(line)
            continue

        if _HEADING_ONLY_RE.match(line):
            continue

        if _BLANK_LINE_RE.match(line):
            blank_run += 1
            if blank_run == 1:
                out.append("")
            continue

        blank_run = 0
        out.append(line.rstrip())

    while out and not out[-1].strip():
        out.pop()

    return "\n".join(out)


def split_message(text: str, max_size: int = MAX_CHUNK_SIZE) -> list[str]:
    """
    تقسیم هوشمندانه متن‌های بلند به بخش‌های کوچک‌تر با رعایت بلوک‌های کد و پاراگراف‌ها.
    """
    if not text:
        return [""]

    if len(text) <= max_size:
        return [text]

    chunks: list[str] = []

    current_chunk: list[str] = []
    current_length = 0
    in_code_block = False
    current_code_lang = ""
    # آیا بخش بعدی باید با بازکردن مجدد بلوک کد شروع شود؟
    pending_reopen = False

    def code_fence() -> str:
        return f"```{current_code_lang}" if current_code_lang else "```"

    def reopen_block() -> None:
        """اگر بخش قبلی داخل بلوک کد بسته شد، بلوک را در بخش جدید باز کن."""
        nonlocal pending_reopen
        if pending_reopen:
            append_line(code_fence())
            pending_reopen = False

    def toggle_fence(line: str) -> None:
        """ورود یا خروج از بلوک کد بر اساس یک خط ```"""
        nonlocal in_code_block, current_code_lang
        if in_code_block:
            in_code_block = False
            current_code_lang = ""
        else:
            in_code_block = True
            # برچسب زبان غیرمعمولِ بلند نباید خودِ خط fence را از سقف پیام بلندتر کند
            current_code_lang = line[3:].strip()[:MAX_CODE_FENCE_LANG]

    def append_line(line: str) -> None:
        nonlocal current_length
        if current_chunk:
            current_length += 1  # \n بین خطوط
        current_chunk.append(line)
        current_length += len(line)

    def flush() -> None:
        """بستن بخش فعلی؛ اگر بلوک کد باز است، آن را می‌بندیم و در بخش بعد باز می‌کنیم."""
        nonlocal current_chunk, current_length, pending_reopen
        if in_code_block:
            append_line("```")
        chunks.append("\n".join(current_chunk))
        current_chunk = []
        current_length = 0
        pending_reopen = in_code_block

    for raw_line in text.split("\n"):
        rest = raw_line
        intact = True  # هنوز همان خط اصلی است (بررسی ``` فقط برای خط دست‌نخورده)

        while True:
            stripped = rest.strip()
            is_fence = intact and stripped.startswith("```")

            # فضای لازم برای بستن بلوک کد در همین بخش
            # (بلوک بازِ باقی‌مانده یا بلوکی که همین خط باز می‌کند، هر دو به ``` نیاز دارند)
            if is_fence:
                reserve = 0 if in_code_block else len("```") + 1
            else:
                reserve = len("```") + 1 if in_code_block else 0

            reopen_length = len(code_fence()) + 1 if pending_reopen else 0
            separator = 1 if current_chunk else 0
            available = max_size - current_length - reopen_length

            if separator + len(rest) + reserve <= available:
                reopen_block()
                if is_fence:
                    # خط fence به شکل استاندارد نوشته می‌شود تا برچسب زبان کوتاه‌شده
                    # با بلوک‌های بازشدنی در بخش‌های بعدی دقیقاً یکسان بماند
                    toggle_fence(stripped)
                    append_line(code_fence())
                else:
                    append_line(rest)
                break

            # جای کافی نیست؛ بخش فعلی را می‌بندیم و دوباره تلاش می‌کنیم
            if current_chunk:
                flush()
                continue

            if is_fence:
                # تنها با سقف‌های بسیار کوچک رخ می‌دهد؛ خط fence قابل شکستن نیست
                reopen_block()
                toggle_fence(stripped)
                append_line(code_fence())
                break

            # حتی یک بخش خالی هم جا نمی‌کند: خط باید اجباری شکسته شود
            capacity = max(1, available - separator - reserve)
            reopen_block()
            append_line(rest[:capacity])
            rest = rest[capacity:]
            intact = False

            if not rest:
                break
            flush()

    if current_chunk:
        if in_code_block:
            append_line("```")
        chunks.append("\n".join(current_chunk))

    return chunks


def format_response_with_thinking(
    answer: str,
    thinking: str | None = None,
    show_thinking: bool = False,
) -> str:
    """
    ترکیب بخش استدلال و پاسخ نهایی برای نمایش به کاربر.
    """
    if not thinking or not show_thinking:
        return answer

    # فرمت‌بندی تفکر به صورت نقل‌قول یا بلوک مشخص
    formatted_thinking = (
        "💭 **فرآیند تحلیل و استدلال مدل:**\n> " + "\n> ".join(thinking.split("\n")) + "\n\n"
    )

    return f"{formatted_thinking}{answer}"
