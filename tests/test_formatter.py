from src.formatter import format_response_with_thinking, split_message, tidy_markdown


def test_split_message_short():
    text = "این یک پیام کوتاه است."
    chunks = split_message(text, max_size=100)
    assert chunks == [text]


def test_split_message_long_paragraphs():
    p1 = "الف" * 60
    p2 = "ب" * 60
    text = f"{p1}\n{p2}"

    chunks = split_message(text, max_size=80)
    # هر پاراگراف از سقف مجاز بلندتر است، پس باید حتماً شکسته شود (نه یک پیام بزرگ‌تر از سقف)
    assert len(chunks) == 4
    assert all(len(chunk) <= 80 for chunk in chunks)
    assert "".join(chunks).replace("\n", "") == p1 + p2


def test_split_message_preserves_code_block():
    code_lines = ["line " + str(i) for i in range(20)]
    full_code = "```python\n" + "\n".join(code_lines) + "\n```"

    chunks = split_message(full_code, max_size=60)
    assert len(chunks) > 1

    # Chunk 0 starts with ```python and should be closed with ```
    assert chunks[0].startswith("```python")
    assert chunks[0].endswith("```")

    # Chunk 1 should re-open with ```python
    assert chunks[1].startswith("```python")


def test_format_response_with_thinking():
    answer = "پاسخ سوال شما ۴۲ است."
    thinking = "مدل در حال محاسبه پاسخ نهایی به کل جهان هستی بود."

    formatted = format_response_with_thinking(answer, thinking, show_thinking=True)
    assert "💭" in formatted
    assert "مدل در حال محاسبه" in formatted
    assert answer in formatted

    # When show_thinking is False
    without_thinking = format_response_with_thinking(answer, thinking, show_thinking=False)
    assert without_thinking == answer
    assert "💭" not in without_thinking


def test_split_message_hard_splits_overlong_line():
    text = "x" * 500
    chunks = split_message(text, max_size=100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks) == text


def test_split_message_keeps_fences_balanced_in_every_chunk():
    text = "```\n" + ("a" * 30) + "\n```\nپایان"
    for max_size in range(20, 45):
        chunks = split_message(text, max_size=max_size)
        for chunk in chunks:
            # هر بخش باید بلوک کد متوازن داشته باشد تا فرمت تلگرام خراب نشود
            assert chunk.count("```") % 2 == 0, (max_size, chunk)


def test_split_message_never_exceeds_limit():
    parts = []
    for i in range(40):
        if i % 7 == 0:
            parts.append("```python" if (i // 7) % 2 == 0 else "```")
        elif i % 11 == 0:
            parts.append("y" * 240)  # خط بسیار بلند بدون هیچ فاصله
        else:
            parts.append(f"خط شماره {i} " + ("متن نمونه " * 6))
    text = "\n".join(parts)

    for max_size in (40, 80, 160, 400):
        chunks = split_message(text, max_size=max_size)
        assert all(len(chunk) <= max_size for chunk in chunks), max_size
        assert all(chunk.count("```") % 2 == 0 for chunk in chunks), max_size


def test_split_message_bounds_huge_fence_language_tag():
    # یک برچسب زبان غیرعادیِ بلند قبلاً باعث می‌شد بخش‌ها از سقف عبور کنند
    # و پیام نهایی در تلگرام (سقف ۴۰۹۶) بی‌صدا حذف شود
    text = "```" + "x" * 500 + "\nprint('سلام')\n```\nپایان متن"
    chunks = split_message(text, max_size=100)
    assert chunks, "خروجی نباید خالی باشد"
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert all(chunk.count("```") % 2 == 0 for chunk in chunks)


def test_split_message_keeps_normal_fence_untouched():
    # برچسب‌های متعارف نباید تغییر کنند
    text = "```python\nprint(1)\n```"
    chunks = split_message(text, max_size=1000)
    assert chunks == [text]


def test_tidy_removes_dangling_heading_markers():
    # همان الگویی که کاربر دید: عنوان بی‌محتوا در پایان پاسخ
    text = "من همیشه خوب هستم.\n\n\n##"
    assert tidy_markdown(text) == "من همیشه خوب هستم."
    assert tidy_markdown("پاسخ\n## \nادامه") == "پاسخ\nادامه"


def test_tidy_collapses_blank_line_runs():
    text = "خط اول\n\n\n  \n\nخط دوم"
    assert tidy_markdown(text) == "خط اول\n\nخط دوم"


def test_tidy_strips_trailing_whitespace_and_blank_tail():
    text = "سلام   \nدنیا\t\n\n\n"
    assert tidy_markdown(text) == "سلام\nدنیا"


def test_tidy_never_touches_code_block_content():
    code = "مقدمه\n\n\n```python\nx = 1\n   \n## این عنوان داخل کد است\n\n\ndef f():\n    pass\n```\nپس از کد\n\n\n##"
    out = tidy_markdown(code)
    assert "```python\nx = 1\n   \n## این عنوان داخل کد است\n\n\ndef f():\n    pass\n```" in out
    # بیرون کد باید تمیز شده باشد
    assert out.startswith("مقدمه\n\n```python")
    assert out.endswith("پس از کد")


def test_tidy_keeps_normal_markdown_untouched():
    text = "# عنوان واقعی\n\n- مورد اول\n- مورد دوم\n\n```py\nprint(1)\n```\n\n## بخش دوم\n\nمتن پایانی."
    assert tidy_markdown(text) == text


def test_tidy_empty_and_none_safety():
    assert tidy_markdown("") == ""
