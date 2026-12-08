"""تست‌های ماژول خلاصه‌سازی خودکار."""

import pytest

from src.memory import ChatMessage, MemoryManager
from src.summarizer import (
    _build_transcript,
    extractive_summarize,
    llm_summarize_with,
    summarize_conversation,
)


def _msgs(pairs):
    return [ChatMessage(role=r, content=c) for r, c in pairs]


@pytest.fixture
def roomy_memory(temp_state_dir):
    """حافظه‌ای با سقف پیامِ بالا تا آستانهٔ خلاصه‌سازی (۱۶) قابل عبور باشد."""
    return MemoryManager(state_dir=temp_state_dir, max_turns=30)


def test_build_transcript_labels_roles():
    transcript = _build_transcript(_msgs([("user", "سلام"), ("assistant", "درود!")]))
    assert "کاربر: سلام" in transcript
    assert "دستیار: درود!" in transcript


def test_extractive_summarize_keeps_heads():
    transcript = (
        "کاربر: سلام. من یک پروژهٔ خراش‌دادن داده دارم.\n"
        "دستیار: نکتهٔ اول مهم است. نکتهٔ دوم هم مهم است. نکتهٔ سوم را فراموش نکن.\n"
        "کاربر: با پایتون انجامش می‌دهم.\n"
        "دستیار: عالی است. بیایید شروع کنیم.\n"
    )
    summary = extractive_summarize(transcript)
    assert "پروژهٔ" in summary
    # فقط دو جملهٔ اول از نوبت بلند دستیار نگه داشته می‌شود
    assert "نکتهٔ سوم" not in summary
    assert summary.count("دستیار:") == 2


def test_extractive_summarize_respects_max_chars():
    long_text = "\n".join(f"کاربر: جملهٔ طولانی شماره {i} با کلمات زیاد." for i in range(80))
    summary = extractive_summarize(long_text, max_chars=300)
    assert len(summary) <= 301  # + یک کاراکتر برای «…»


@pytest.mark.asyncio
async def test_summarize_below_threshold_does_nothing(roomy_memory):
    chat_id = 7100
    for i in range(5):
        roomy_memory.add_user_message(chat_id, f"پیام {i}")
        roomy_memory.add_assistant_message(chat_id, f"پاسخ {i}")

    result = await summarize_conversation(roomy_memory, chat_id, threshold=16, keep_recent=6)
    assert result is None
    assert roomy_memory.get_summary(chat_id) == ""
    assert len(roomy_memory.get_history(chat_id)) == 10


@pytest.mark.asyncio
async def test_summarize_above_threshold_uses_llm(roomy_memory):
    chat_id = 7101
    for i in range(12):
        roomy_memory.add_user_message(chat_id, f"پرسش {i}")
        roomy_memory.add_assistant_message(chat_id, f"پاسخ {i}")

    calls = []

    async def fake_llm(transcript: str) -> str:
        calls.append(transcript)
        return "خلاصهٔ آزمایشی: کاربر دربارهٔ موضوعات مختلف پرسید."

    result = await summarize_conversation(
        roomy_memory,
        chat_id,
        threshold=16,
        keep_recent=6,
        llm_summarize=fake_llm,
    )
    assert result == "خلاصهٔ آزمایشی: کاربر دربارهٔ موضوعات مختلف پرسید."
    assert len(calls) == 1
    assert "پرسش ۰" in calls[0] or "پرسش 0" in calls[0]
    # پیام‌های قدیمی حذف و خلاصه ذخیره شده؛ نوبت‌های آخر مانده‌اند
    assert len(roomy_memory.get_history(chat_id)) == 6
    assert roomy_memory.get_summary(chat_id) == result
    # خلاصه باید در پرامپت سیستمی تزریق شود
    system_text = roomy_memory.get_messages_for_llm(chat_id)[0]["content"]
    assert "خلاصهٔ آزمایشی" in system_text


@pytest.mark.asyncio
async def test_summarize_falls_back_to_extractive_on_llm_error(roomy_memory):
    chat_id = 7102
    for i in range(12):
        roomy_memory.add_user_message(chat_id, f"پرسش {i}")
        roomy_memory.add_assistant_message(chat_id, "پاسخ دستیار")

    async def broken_llm(transcript: str) -> str:
        raise RuntimeError("مدل خراب است")

    result = await summarize_conversation(
        roomy_memory,
        chat_id,
        threshold=16,
        keep_recent=6,
        llm_summarize=broken_llm,
    )
    assert result  # پشتیبان استخراجی باید چیزی برگرداند
    assert roomy_memory.get_summary(chat_id) == result


@pytest.mark.asyncio
async def test_summaries_merge_across_runs(roomy_memory):
    chat_id = 7103
    for i in range(12):
        roomy_memory.add_user_message(chat_id, f"دور اول {i}")
        roomy_memory.add_assistant_message(chat_id, "پ")
    roomy_memory.set_summary(chat_id, "خلاصهٔ قبلی")

    async def fake_llm(transcript: str) -> str:
        return "خلاصهٔ دور دوم"

    result = await summarize_conversation(
        roomy_memory, chat_id, threshold=16, keep_recent=6, llm_summarize=fake_llm
    )
    assert "خلاصهٔ قبلی" in result
    assert "خلاصهٔ دور دوم" in result


@pytest.mark.asyncio
async def test_llm_summarize_with_defaults_to_unlimited_timeout(monkeypatch):
    """پیش‌فرض خلاصه‌سازی هم «بدون سقف» است، نه ۶۰ ثانیه سخت‌کدشده."""
    captured: dict = {}

    async def fake_chat_generate(**kwargs):
        captured.update(kwargs)
        return "خلاصه", None, {}

    monkeypatch.setattr("src.llm.chat_generate", fake_chat_generate)
    result = await llm_summarize_with(
        "کاربر: سلام", host="http://localhost:11434", model="qwen2.5:14b"
    )

    assert result == "خلاصه"
    assert captured["timeout"] == 0
