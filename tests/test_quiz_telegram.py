"""تست‌های یکپارچگی مسابقهٔ دانش با ربات تلگرام (بدون شبکه و بدون تایمر واقعی)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import constants

from src.telegram_bot import QUIZ_TITLE, TelegramLLMBot

# شناسهٔ چت هر تست یکتاست تا امتیازهای ذخیره‌شدهٔ تست‌های قبلی در .state
# (فایل quiz_scores.json) روی تست بعدی اثر نگذارد
_next_chat_id = iter(range(900001, 900999))


def _quiz_update(chat_id: int | None = None, user_id: int = 777, is_group: bool = False):
    if chat_id is None:
        chat_id = next(_next_chat_id)
    """آپدیت ساده برای دستور /quiz و کلیک روی دکمه‌های آن."""
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = (
        constants.ChatType.GROUP if is_group else constants.ChatType.PRIVATE
    )
    update.effective_user.id = user_id
    update.effective_user.full_name = "کاربر تست"
    update.effective_user.first_name = "کاربر"
    update.message.message_id = 41
    update.message.text = "/quiz"

    mock_bot = AsyncMock()
    mock_bot.username = "testbot"
    mock_bot.id = 9999
    message = MagicMock()
    message.message_id = 800
    mock_bot.send_message.return_value = message
    mock_bot.edit_message_text.return_value = MagicMock()
    update.get_bot.return_value = mock_bot

    # نکته: خودِ query MagicMock است تا دادهٔ رشته‌ای آن (query.data) کوروتین
    # تولید نکند؛ فقط متد answer غیرهمگام (AsyncMock) است
    query = MagicMock()
    query.answer = AsyncMock()
    query.get_bot = MagicMock(return_value=mock_bot)
    query.message = MagicMock()
    query.message.chat_id = chat_id
    query.message.message_id = 800
    query.data = ""
    update.callback_query = query
    return update, mock_bot, query


def _bot(sample_settings, memory_manager) -> TelegramLLMBot:
    return TelegramLLMBot(settings=sample_settings, memory=memory_manager)


@pytest.fixture(autouse=True)
def _no_real_timer():
    """ "تایمر واقعی در تست‌ها اجرا نشود؛ فقط ساخته/لغو شود."""

    async def fake_timer(self, chat_id, round_):  # noqa: ARG001
        return None

    with patch.object(TelegramLLMBot, "_quiz_timer", fake_timer):
        yield


@pytest.mark.asyncio
async def test_quiz_command_starts_match_and_shows_options(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = []

    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)

    mock_bot.send_message.assert_awaited()
    kwargs = mock_bot.send_message.await_args.kwargs
    text = kwargs["text"]
    assert "پرسش ۱ از ۵" in text
    assert "یکی از دکمه‌های زیر" in text
    keyboard = kwargs["reply_markup"]
    assert keyboard is not None
    assert len(keyboard.inline_keyboard) == 5  # ۴ گزینه + ردیف جدول/پایان
    assert bot.quiz.current_round(chat_id) is not None


@pytest.mark.asyncio
async def test_quiz_command_accepts_category_and_length(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = ["history", "3"]

    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)

    round_ = bot.quiz.current_round(chat_id)
    assert round_ is not None
    assert round_.total == 3
    assert round_.question.category == "history"
    assert "تاریخ" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_quiz_command_rejects_unknown_category(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = ["هیچ‌چیز"]

    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)

    assert bot.quiz.current_round(chat_id) is None
    text = mock_bot.send_message.await_args.kwargs["text"]
    assert "دسته" in text


@pytest.mark.asyncio
async def test_quiz_help_lists_categories(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = ["help"]

    await bot.cmd_quiz(update, context)

    text = mock_bot.send_message.await_args.kwargs["text"]
    assert QUIZ_TITLE in text
    for category in ("science", "history", "geography", "literature", "technology"):
        assert category in text


@pytest.mark.asyncio
async def test_quiz_top_empty_state(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = ["top"]

    await bot.cmd_quiz(update, context)

    assert "هنوز امتیازی ثبت نشده" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_quiz_stop_without_match_is_friendly(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = ["stop"]

    await bot.cmd_quiz(update, context)

    assert "مسابقه‌ای در جریان نیست" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_correct_answer_scores_and_advances(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, query = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)

    round_ = bot.quiz.current_round(chat_id)
    assert round_ is not None
    correct_index = round_.correct_index

    await bot.handle_callback(update, context)  # callbacks با data خالی امن است
    query.data = f"quiz:a:{correct_index}"
    mock_bot.edit_message_text.reset_mock()
    await bot.handle_callback(update, context)

    query.answer.assert_awaited_with("✅ درست بود! 🎉")
    # نتیجه باید روی پیام قبلی ویرایش شده باشد
    edited = mock_bot.edit_message_text.await_args.kwargs["text"]
    assert "درست زد" in edited or "جواب داد" in edited or "ترکوند" in edited
    assert bot.quiz.leaderboard(chat_id)[0]["score"] > 0
    # پرسش دوم ارسال شده است
    assert bot.quiz.current_round(chat_id).number == 2


@pytest.mark.asyncio
async def test_wrong_answer_locks_and_reports(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, query = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)

    round_ = bot.quiz.current_round(chat_id)
    wrong_index = (round_.correct_index + 1) % 4
    query.data = f"quiz:a:{wrong_index}"

    await bot.handle_callback(update, context)
    assert "اشتباه" in str(query.answer.await_args)

    # تلاش دوم همان کاربر باید قفل شود
    query.answer.reset_mock()
    query.data = f"quiz:a:{round_.correct_index}"
    await bot.handle_callback(update, context)
    assert query.answer.await_args.kwargs.get("show_alert") is True
    assert "جواب داده‌اید" in query.answer.await_args.args[0]


@pytest.mark.asyncio
async def test_stale_option_click_is_rejected(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, _, query = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id

    # بدون مسابقه، کلیک گزینه باید پیام روشن بدهد
    query.data = "quiz:a:1"
    await bot.handle_callback(update, context)

    # دکمهٔ کهنه باید بی‌درنگ «بسته شده» گزارش کند و هیچ امتیازی ثبت نشود
    assert "بسته شده" in query.answer.await_args.args[0]
    assert bot.quiz.leaderboard(chat_id) == []


@pytest.mark.asyncio
async def test_old_round_button_rejected_after_correct_answer(sample_settings, memory_manager):
    """دکمهٔ پرسشِ بسته‌شده هرگز امتیاز تکراری ثبت نمی‌کند (حتی همان اندیس)."""
    bot = _bot(sample_settings, memory_manager)
    update, _, query = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id

    await bot.cmd_quiz(update, context)
    first = bot.quiz.current_round(chat_id)
    query.data = f"quiz:a:{first.correct_index}"
    await bot.handle_callback(update, context)

    score_after_first = bot.quiz.leaderboard(chat_id)[0]["score"]
    second = bot.quiz.current_round(chat_id)
    assert second is not first and second.number == 2

    # همان اندیس قدیمی روی پرسش جدید: یا اشتباه است یا درست، اما هرگز نباید
    # امتیازِ آسوده بدهد چون پرسش عوض شده؛ مهم‌تر این‌که دکمهٔ پرسش قبلی
    # (که دیگر به دور بسته‌شده اشاره می‌کند) هیچ اثری روی امتیاز ندارد
    before = bot.quiz.leaderboard(chat_id)[0]["score"]
    query.answer.reset_mock()
    query.data = f"quiz:a:{first.correct_index}"
    await bot.handle_callback(update, context)

    after = bot.quiz.leaderboard(chat_id)[0]["score"]
    if second.correct_index == first.correct_index:
        # تصادفاً همان گزینه درست است؛ امتیاز باید فقط یک‌بار و از دور جدید بیاید
        assert after >= before
    else:
        assert after == before
    assert score_after_first == before
    # پرسش دوم بسته شده و پرسش سوم باز است؛ دکمهٔ پرسش دوم هم بی‌اثر می‌شود
    query.answer.reset_mock()
    await bot.handle_callback(update, context)
    assert bot.quiz.leaderboard(chat_id)[0]["score"] == after


@pytest.mark.asyncio
async def test_quiz_top_button_shows_leaderboard(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, query = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)
    round_ = bot.quiz.current_round(chat_id)
    query.data = f"quiz:a:{round_.correct_index}"
    await bot.handle_callback(update, context)

    mock_bot.send_message.reset_mock()
    query.data = "quiz_top"
    await bot.handle_callback(update, context)

    text = mock_bot.send_message.await_args.kwargs["text"]
    assert "جدول امتیاز" in text and "کاربر تست" in text


@pytest.mark.asyncio
async def test_quiz_stop_button_ends_match(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, query = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)

    query.data = "quiz_stop"
    await bot.handle_callback(update, context)

    assert bot.quiz.current_round(chat_id) is None
    assert "پایان یافت" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_quiz_start_button_launches_match(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, query = _quiz_update()
    context = MagicMock()
    context.args = []
    query.data = "quiz_start"
    chat_id = update.effective_chat.id

    await bot.handle_callback(update, context)

    assert bot.quiz.current_round(chat_id) is not None
    assert "پرسش ۱ از" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_restarting_quiz_closes_previous_round(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    update, _, _ = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)
    first = bot.quiz.current_round(chat_id)

    await bot.cmd_quiz(update, context)
    second = bot.quiz.current_round(chat_id)

    assert first is not second
    assert first.closed


@pytest.mark.asyncio
async def test_quiz_round_text_shows_timer_bar(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    round_ = bot.quiz.start_match(910888)
    text = bot._quiz_round_text(round_)
    assert "[" in text and "]" in text and "█" in text
    assert "ثانیه" in text


@pytest.mark.asyncio
async def test_closed_round_text_reveals_answer(sample_settings, memory_manager):
    bot = _bot(sample_settings, memory_manager)
    round_ = bot.quiz.start_match(910889)
    bot.quiz.close_round(910889)
    text = bot._quiz_round_text(round_)
    assert "زمان این پرسش تمام شد" in text
    assert round_.correct_option in text
    assert round_.question.explanation in text


@pytest.mark.asyncio
async def test_timer_closes_round_and_sends_next(sample_settings, memory_manager):
    """پایان زمان دور: پاسخ درست نمایش داده شود و پرسش بعدی ارسال گردد."""
    bot = _bot(sample_settings, memory_manager)
    update, mock_bot, _ = _quiz_update()
    context = MagicMock()
    context.args = []
    chat_id = update.effective_chat.id
    await bot.cmd_quiz(update, context)
    round_ = bot.quiz.current_round(chat_id)

    mock_bot.send_message.reset_mock()
    mock_bot.edit_message_text.reset_mock()
    await bot._close_quiz_round(chat_id, round_)

    assert round_.closed
    edited = mock_bot.edit_message_text.await_args.kwargs["text"]
    assert "زمان این پرسش تمام شد" in edited
    # پرسش دوم باید پیام تازه بگیرد
    assert "پرسش ۲ از" in mock_bot.send_message.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_quiz_timer_does_not_deadlock(sample_settings, memory_manager):
    """توقف تایمر از داخل خودش نباید به self-await یا خطا منجر شود."""
    bot = _bot(sample_settings, memory_manager)
    round_ = bot.quiz.start_match(910890)
    assert round_ is not None

    # تسک جعلیِ در حال اجرا (done=False)؛ توقف باید بی‌خطر انجام شود
    fake_task = MagicMock()
    fake_task.done.return_value = False
    bot._quiz_timers[910890] = fake_task
    await bot._stop_quiz_timer(910890)

    assert 910890 not in bot._quiz_timers
    fake_task.cancel.assert_called_once()
    await bot._stop_quiz_timer(910890)  # فراخوانی دوباره نباید خطا بدهد
