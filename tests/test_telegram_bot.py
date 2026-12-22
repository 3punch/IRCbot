from unittest.mock import AsyncMock, MagicMock

import pytest

from src.telegram_bot import TelegramLLMBot


def test_build_application(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    app = bot.build_application()
    assert app is not None
    # Check that handlers were added
    handlers = app.handlers[0]
    assert len(handlers) >= 6


@pytest.mark.asyncio
async def test_cmd_reset(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 9876
    memory_manager.add_user_message(chat_id, "سلام")
    assert memory_manager.get_stats(chat_id)["turns"] == 1

    update = MagicMock()
    update.effective_chat.id = chat_id
    mock_bot = AsyncMock()
    update.get_bot.return_value = mock_bot
    context = MagicMock()

    await bot.cmd_reset(update, context)

    # After reset, memory should have 0 turns
    assert memory_manager.get_stats(chat_id)["turns"] == 0
    mock_bot.send_message.assert_called_once()
    sent_text = mock_bot.send_message.call_args[1]["text"]
    # پیام تبریک باید یکی از حالت‌های شادِ تعریف‌شده باشد
    from src.telegram_bot import RESET_REPLIES

    assert sent_text in RESET_REPLIES


@pytest.mark.asyncio
async def test_cmd_start(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 1234
    update = MagicMock()
    update.effective_chat.id = chat_id
    mock_bot = AsyncMock()
    update.get_bot.return_value = mock_bot
    context = MagicMock()

    await bot.cmd_start(update, context)

    mock_bot.send_message.assert_called_once()
    call_kwargs = mock_bot.send_message.call_args[1]
    assert "خوش آمدید" in call_kwargs["text"]
    assert call_kwargs["reply_markup"] is not None


@pytest.mark.asyncio
async def test_cmd_persona_custom(sample_settings, memory_manager):
    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "1234"}),
        memory=memory_manager,
    )
    chat_id = 1234
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_user.id = 1234
    mock_bot = AsyncMock()
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.args = ["شما", "یک", "ربات", "طنزپرداز", "هستید"]

    await bot.cmd_persona(update, context)

    mock_bot.send_message.assert_called_once()
    session = memory_manager.get_or_create_session(chat_id)
    assert session.custom_system_prompt == "شما یک ربات طنزپرداز هستید"


@pytest.mark.asyncio
async def test_handle_callback_persona(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 1234
    update = MagicMock()
    update.effective_chat.id = chat_id
    mock_bot = AsyncMock()
    query = AsyncMock()
    query.data = "set_persona:coder"
    # get_bot در PTB همگام است، بنابراین نباید AsyncMock باشد
    query.get_bot = MagicMock(return_value=mock_bot)
    update.callback_query = query
    context = MagicMock()

    await bot.handle_callback(update, context)

    query.answer.assert_called_once()
    mock_bot.edit_message_text.assert_called_once()
    session = memory_manager.get_or_create_session(chat_id)
    assert session.persona_id == "coder"


@pytest.mark.asyncio
async def test_group_message_without_tag_or_reply_is_ignored(sample_settings, memory_manager):
    from unittest.mock import patch

    from telegram import constants

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -1001234567

    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = constants.ChatType.GROUP
    update.message.message_id = 7
    update.message.text = "سلام بچه‌ها امروز هوا چطوره؟"
    update.message.reply_to_message = None
    update.message.entities = []
    update.message.caption_entities = []

    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = "testbot"
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    with patch("src.telegram_bot.stream_generate") as mock_stream:
        await bot.handle_text_message(update, context)

    mock_stream.assert_not_called()
    assert memory_manager.get_stats(chat_id)["messages_count"] == 0
    mock_bot.send_message.assert_not_called()
    mock_bot.set_message_reaction.assert_not_called()


@pytest.mark.asyncio
async def test_group_reply_to_bot_is_answered_without_mention(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -1001234000
    update, context, mock_bot = _group_update_mock(chat_id, 91, "این پیام قبلی یعنی چی؟")
    update.message.reply_to_message = MagicMock()
    update.message.reply_to_message.from_user.id = mock_bot.id

    async def fake_stream(**kwargs):
        yield "توضیح پیام قبلی"

    placeholder = MagicMock()
    placeholder.message_id = 92
    mock_bot.send_message.return_value = placeholder
    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream()):
        await bot.handle_text_message(update, context)

    assert mock_bot.edit_message_text.await_count >= 1
    assert memory_manager.get_stats(chat_id)["messages_count"] == 2


@pytest.mark.asyncio
async def test_group_photo_without_tag_is_ignored_before_download(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update = MagicMock()
    update.effective_chat.id = -1001234001
    update.effective_chat.type = "supergroup"
    update.message.photo = [MagicMock(file_id="photo-id")]
    update.message.text = None
    update.message.caption = "عکس"
    update.message.caption_entities = []
    update.message.reply_to_message = None
    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = "testbot"
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    await bot.handle_photo(update, context)

    mock_bot.get_file.assert_not_awaited()
    mock_bot.set_message_reaction.assert_not_awaited()


@pytest.mark.asyncio
async def test_group_message_replied_with_tag(sample_settings, memory_manager):
    from unittest.mock import patch

    from telegram import constants

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -1001234567

    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = constants.ChatType.SUPERGROUP
    update.message.message_id = 42
    update.message.text = "@testbot پایتون چیه؟"
    update.message.reply_to_message = None
    update.message.entities = []

    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = "testbot"
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "پایتون یک زبان برنامه‌نویسی است."

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch(
        "src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream()
    ) as mock_stream:
        await bot.handle_text_message(update, context)

    mock_stream.assert_called_once()
    # پیام اول فقط پیش‌نمایش است و در گروه باید ریپلای روی پیام کاربر باشد
    sent_kwargs = mock_bot.send_message.call_args[1]
    assert sent_kwargs["reply_to_message_id"] == 42
    assert mock_bot.send_message.call_count == 1
    # پاسخ نهایی روی همان پیام پیش‌نمایش ویرایش می‌شود
    edit_kwargs = mock_bot.edit_message_text.call_args[1]
    assert edit_kwargs["message_id"] == 77
    assert "پایتون یک زبان" in edit_kwargs["text"]
    assert memory_manager.get_stats(chat_id)["messages_count"] == 2


@pytest.mark.asyncio
async def test_stream_failure_keeps_partial_answer(sample_settings, memory_manager):
    from unittest.mock import patch

    from src.llm import OllamaTimeoutError

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 555

    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = "private"
    update.message.message_id = 11
    update.message.text = "یک کد طولانی بنویس"

    mock_bot = AsyncMock()
    mock_bot.username = "testbot"
    mock_bot.id = 9999
    placeholder = MagicMock()
    placeholder.message_id = 88
    mock_bot.send_message.return_value = placeholder
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    async def broken_stream(**kwargs):
        yield "بخشی از پاسخ"
        raise OllamaTimeoutError("زمان تمام شد")

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: broken_stream()):
        await bot.handle_text_message(update, context)

    # متن ناقص نباید با نمایش خطا از بین برود
    text = mock_bot.edit_message_text.call_args[1]["text"]
    assert "بخشی از پاسخ" in text
    assert "پاسخ ناقص ماند" in text


@pytest.mark.asyncio
async def test_auto_stop_uses_stop_running(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    app = MagicMock()

    await bot._auto_stop(app, 0)

    # app.stop() از داخل Task باعث Deadlock می‌شد؛ باید stop_running صدا زده شود
    app.stop_running.assert_called_once()
    app.stop.assert_not_called()


@pytest.mark.asyncio
async def test_concurrent_messages_for_same_chat_are_serialized(sample_settings, memory_manager):
    import asyncio
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 4321
    active = 0
    overlapped = False

    async def fake_stream(**kwargs):
        nonlocal active, overlapped
        active += 1
        if active > 1:
            overlapped = True
        await asyncio.sleep(0.02)
        yield "پاسخ"
        active -= 1

    def make_update(message_id: int, text: str):
        update = MagicMock()
        update.effective_chat.id = chat_id
        update.effective_chat.type = "private"
        update.message.message_id = message_id
        update.message.text = text
        mock_bot = AsyncMock()
        mock_bot.username = "testbot"
        mock_bot.id = 9999
        placeholder = MagicMock()
        placeholder.message_id = message_id + 100
        mock_bot.send_message.return_value = placeholder
        update.get_bot.return_value = mock_bot
        return update

    context = MagicMock()
    first = make_update(1, "پرسش اول")
    second = make_update(2, "پرسش دوم")

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream()):
        await asyncio.gather(
            bot.handle_text_message(first, context),
            bot.handle_text_message(second, context),
        )

    # بدون قفل هر چت، دو فراخوانی مدل هم‌زمان اجرا می‌شدند
    assert overlapped is False
    # ترتیب پرسش/پاسخ باید جفت و مرتب بماند
    roles = [m.role for m in memory_manager.get_or_create_session(chat_id).messages]
    assert roles == ["user", "assistant", "user", "assistant"]


@pytest.mark.asyncio
async def test_queued_message_gets_queue_position_notice(sample_settings, memory_manager):
    """پیام دومی که پشت پیام در حال پردازش همان چت در صف می‌ماند،
    همان لحظه پیام «نوبتت در صف: ۱» می‌گیرد."""
    import asyncio
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 4322
    started = asyncio.Event()
    release = asyncio.Event()

    def make_update(message_id: int, text: str):
        update = MagicMock()
        update.effective_chat.id = chat_id
        update.effective_chat.type = "private"
        update.message.message_id = message_id
        update.message.text = text
        mock_bot = AsyncMock()
        mock_bot.username = "testbot"
        mock_bot.id = 9999
        placeholder = MagicMock()
        placeholder.message_id = message_id + 100
        mock_bot.send_message.return_value = placeholder
        update.get_bot.return_value = mock_bot
        return update, mock_bot

    async def fake_stream(**kwargs):
        if not started.is_set():
            started.set()
            await release.wait()
        yield "پاسخ"

    context = MagicMock()
    first, _ = make_update(1, "پرسش اول")
    second, second_bot = make_update(2, "پرسش دوم")

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream()):
        first_task = asyncio.create_task(bot.handle_text_message(first, context))
        await asyncio.wait_for(started.wait(), timeout=5)
        second_task = asyncio.create_task(bot.handle_text_message(second, context))
        for _ in range(100):
            texts = [c[1]["text"] for c in second_bot.send_message.call_args_list]
            if any("نوبتت در صف: ۱" in t for t in texts):
                break
            await asyncio.sleep(0.01)
        release.set()
        await asyncio.wait_for(asyncio.gather(first_task, second_task), timeout=5)

    queued_texts = [c[1]["text"] for c in second_bot.send_message.call_args_list]
    assert any("نوبتت در صف: ۱" in t for t in queued_texts)
    # شمارندهٔ صف پس از پایان کار خالی می‌شود
    assert bot._queue_waiters == {}


def test_retry_after_seconds_handles_int_and_timedelta():
    from datetime import timedelta

    from telegram.error import RetryAfter

    from src.telegram_bot import _retry_after_seconds

    assert _retry_after_seconds(RetryAfter(2)) == pytest.approx(2.5)
    assert _retry_after_seconds(RetryAfter(timedelta(seconds=1))) == pytest.approx(1.5)


@pytest.mark.asyncio
async def test_send_message_retries_after_flood_control(
    sample_settings, memory_manager, monkeypatch
):
    from telegram.error import RetryAfter

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update = MagicMock()
    update.effective_chat.id = 777
    mock_bot = AsyncMock()
    update.get_bot.return_value = mock_bot
    mock_bot.send_message.side_effect = [RetryAfter(2), MagicMock()]

    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("src.telegram_bot.asyncio.sleep", fake_sleep)

    await bot._send_safe_message(update, "سلام")

    # اولین ارسال با محدودیت نرخ رد شد و پس از صبر، ارسال دوباره انجام شد
    assert mock_bot.send_message.call_count == 2
    assert waits and waits[0] == pytest.approx(2.5)


def _private_update(chat_id: int, user_id: int, message_id: int, text: str):
    """ساخت آپدیت سادهٔ چت خصوصی به همراه ربات ماک."""
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = "private"
    update.effective_user.id = user_id
    update.message.message_id = message_id
    update.message.text = text
    # پیام تازه؛ نگهبان سن پیام باید از این رد شود
    from datetime import datetime, timezone

    update.callback_query = None  # آپدیت متنی کلیک دکمه نیست
    update.message.date = datetime.now(timezone.utc)
    update.effective_message.date = datetime.now(timezone.utc)
    mock_bot = AsyncMock()
    mock_bot.username = "testbot"
    mock_bot.id = 9999
    placeholder = MagicMock()
    placeholder.message_id = message_id + 100
    mock_bot.send_message.return_value = placeholder
    update.get_bot.return_value = mock_bot
    return update, mock_bot


@pytest.mark.asyncio
async def test_guard_access_blocks_unknown_user(sample_settings, memory_manager):
    from telegram.ext import ApplicationHandlerStop

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"allowed_user_ids": "111"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=555, user_id=222, message_id=1, text="سلام")

    with pytest.raises(ApplicationHandlerStop):
        await bot._guard_access(update, MagicMock())

    assert "مجاز نیست" in mock_bot.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_drop_stale_update_rejects_old_message(sample_settings, memory_manager):
    from datetime import datetime, timedelta, timezone

    from telegram.ext import ApplicationHandlerStop

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=555, user_id=111, message_id=1, text="سلام")
    update.message.date = datetime.now(timezone.utc) - timedelta(days=2)  # پیرتر از سقف ۲۴ ساعت
    update.effective_message.date = update.message.date

    with pytest.raises(ApplicationHandlerStop):
        await bot._guard_access(update, MagicMock())

    mock_bot.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_drop_stale_update_accepts_message_from_handover_gap(sample_settings, memory_manager):
    """پیام صفِ تعویض سالم رد نمی‌شود؛ سن آن نزدیک ۶۰ دقیقه است، سقف پیش‌فرض ۲۴ ساعت."""
    from datetime import datetime, timedelta, timezone

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=555, user_id=111, message_id=1, text="سلام")
    # ~۲۰ دقیقه خالی‌ماندن بین دو Job + ~۴۰ دقیقه setupِ اجرای بعدی
    update.message.date = datetime.now(timezone.utc) - timedelta(seconds=3600)
    update.effective_message.date = update.message.date

    await bot._guard_access(update, MagicMock())  # نباید ApplicationHandlerStop بدهد

    mock_bot.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_drop_stale_update_disabled_with_zero(sample_settings, memory_manager):
    from datetime import datetime, timedelta, timezone

    bot_settings = sample_settings.model_copy(update={"max_update_age_seconds": 0})
    bot = TelegramLLMBot(settings=bot_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=555, user_id=111, message_id=1, text="سلام")
    update.message.date = datetime.now(timezone.utc) - timedelta(days=3)
    update.effective_message.date = update.message.date

    await bot._guard_access(update, MagicMock())

    mock_bot.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_drop_stale_update_keeps_message_from_long_outage(sample_settings, memory_manager):
    """فاصلهٔ واقعی بین دو ران تا حدود ۲۰ ساعت دیده شده؛ چنین پیامی نباید دور ریخته شود."""
    from datetime import datetime, timedelta, timezone

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=555, user_id=111, message_id=1, text="سلام")
    update.message.date = datetime.now(timezone.utc) - timedelta(hours=20)
    update.effective_message.date = update.message.date

    await bot._guard_access(update, MagicMock())  # نباید ApplicationHandlerStop بدهد

    mock_bot.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_drop_stale_update_never_drops_button_click(sample_settings, memory_manager):
    """کلیک تازه روی دکمهٔ ساعتها-قدیمی نباید رد شود؛ نگهبان فقط پیام کهنه را رد می‌کند."""
    from datetime import datetime, timedelta, timezone

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=555, user_id=111, message_id=1, text="")
    # پیام همراه دکمه ساعتها قبل فرستاده شده، اما خودِ کلیک تازه است
    update.effective_message.date = datetime.now(timezone.utc) - timedelta(days=2)
    update.callback_query = MagicMock()
    update.callback_query.data = "btn_joke"

    await bot._guard_access(update, MagicMock())  # نباید ApplicationHandlerStop بدهد

    mock_bot.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_guard_access_allows_listed_user(sample_settings, memory_manager):
    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"allowed_user_ids": "111"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=555, user_id=111, message_id=1, text="سلام")

    await bot._guard_access(update, MagicMock())

    mock_bot.send_message.assert_not_called()


@pytest.mark.asyncio
async def test_model_command_is_owner_only(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "111"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=1234, user_id=222, message_id=1, text="/model")

    with patch(
        "src.telegram_bot.get_available_models", new=AsyncMock(return_value=["m"])
    ) as models:
        await bot.cmd_model(update, MagicMock())

    models.assert_not_called()
    assert "فقط برای مالک" in mock_bot.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_model_command_allows_owner(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "1234"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=1234, user_id=1234, message_id=1, text="/model")

    with patch(
        "src.telegram_bot.get_available_models",
        new=AsyncMock(return_value=["qwen2.5:14b"]),
    ):
        await bot.cmd_model(update, MagicMock())

    text = mock_bot.send_message.call_args[1]["text"]
    assert "qwen2.5:14b" in text
    assert "فقط برای مالک" not in text


@pytest.mark.asyncio
async def test_custom_persona_is_owner_only(sample_settings, memory_manager):
    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "111"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=1234, user_id=222, message_id=1, text="/persona")
    context = MagicMock()
    context.args = ["شما", "ربات", "طنزپرداز", "هستید"]

    await bot.cmd_persona(update, context)

    assert memory_manager.get_or_create_session(1234).custom_system_prompt is None
    assert "فقط برای مالک" in mock_bot.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_model_callback_is_owner_only(sample_settings, memory_manager):
    from src.telegram_bot import OWNER_ONLY_MESSAGE

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "111"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=1234, user_id=222, message_id=1, text="")
    query = AsyncMock()
    query.data = "set_model:llama3.3:70b"
    query.get_bot = MagicMock(return_value=mock_bot)
    update.callback_query = query

    await bot.handle_callback(update, MagicMock())

    query.answer.assert_awaited_once_with(OWNER_ONLY_MESSAGE, show_alert=True)
    mock_bot.edit_message_text.assert_not_called()
    assert memory_manager.get_model(1234, "default") == "default"


@pytest.mark.asyncio
async def test_handle_document_feeds_file_to_model(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=321, user_id=654, message_id=5, text="")
    update.message.document.file_name = "notes.md"
    update.message.document.file_size = 12
    update.message.document.file_id = "file-1"
    update.message.caption = "این فایل را خلاصه کن"
    update.message.entities = []
    update.message.caption_entities = []

    telegram_file = MagicMock()
    telegram_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"# hello\nworld"))
    mock_bot.get_file = AsyncMock(return_value=telegram_file)
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "خلاصه: سلام دنیا"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream()):
        await bot.handle_document(update, context)

    history = memory_manager.get_history(321)
    assert history[0].role == "user"
    assert "hello" in history[0].content
    assert "این فایل را خلاصه کن" in history[0].content
    assert history[1].content == "خلاصه: سلام دنیا"


@pytest.mark.asyncio
async def test_handle_document_rejects_binary_files(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=322, user_id=654, message_id=6, text="")
    update.message.document.file_name = "scan.pdf"
    update.message.document.file_size = 100
    update.message.document.file_id = "file-2"
    update.message.entities = []
    update.message.caption_entities = []
    context = MagicMock()
    context.bot = mock_bot

    await bot.handle_document(update, context)

    mock_bot.get_file.assert_not_called()
    assert "فقط فایل‌های متنی" in mock_bot.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_cmd_export_sends_markdown_file(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    memory_manager.add_user_message(77, "سلام")
    memory_manager.add_assistant_message(77, "درود")
    update, mock_bot = _private_update(chat_id=77, user_id=1, message_id=1, text="/export")

    await bot.cmd_export(update, MagicMock())

    kwargs = mock_bot.send_document.call_args[1]
    assert kwargs["filename"] == "chat-77.md"
    # bytes ارسال می‌شود تا تلاش دوباره پس از محدودیت نرخ، استریم مصرف‌شده نفرستد
    payload = kwargs["document"]
    assert isinstance(payload, bytes)
    text = payload.decode("utf-8")
    assert "سلام" in text
    assert "درود" in text


@pytest.mark.asyncio
async def test_cmd_undo_removes_last_turn(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    memory_manager.add_user_message(88, "پرسش")
    memory_manager.add_assistant_message(88, "پاسخ")
    update, mock_bot = _private_update(chat_id=88, user_id=1, message_id=1, text="/undo")

    await bot.cmd_undo(update, MagicMock())

    assert memory_manager.get_stats(88)["messages_count"] == 0
    from src.telegram_bot import UNDO_REPLIES

    sent_text = mock_bot.send_message.call_args[1]["text"]
    assert sent_text in [reply.format(removed=2) for reply in UNDO_REPLIES]


def test_decode_document_handles_boms_and_invalid_bytes():
    from src.telegram_bot import _decode_document

    assert _decode_document("سلام".encode("utf-16")) == "سلام"
    assert _decode_document("سلام".encode("utf-8-sig")) == "سلام"
    # بایت نامعتبر نباید کل فایل را دور بریزد
    assert _decode_document(b"\xffhello") == "\ufffdhello"


@pytest.mark.asyncio
async def test_model_buttons_use_index_for_long_names(sample_settings, memory_manager):
    from unittest.mock import patch

    long_name = "hf.co/igorls/gemma-4-12B-it-heretic-GGUF:Q4_K_M-extra-long-suffix"
    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "1"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=1234, user_id=1, message_id=1, text="/model")

    with patch("src.telegram_bot.get_available_models", new=AsyncMock(return_value=[long_name])):
        await bot.cmd_model(update, MagicMock())

    markup = mock_bot.send_message.call_args[1]["reply_markup"]
    buttons = [button for row in markup.inline_keyboard for button in row]
    # callback_data تلگرام سقف ۶۴ بایت دارد؛ نام بلند مدل نباید آن را بشکند
    assert all(len(button.callback_data.encode()) <= 64 for button in buttons)
    target = next(b for b in buttons if b.callback_data.startswith("set_model:"))
    assert target.callback_data == "set_model:0"

    query = AsyncMock()
    query.data = "set_model:0"
    query.get_bot = MagicMock(return_value=mock_bot)
    update.callback_query = query

    await bot.handle_callback(update, MagicMock())

    assert memory_manager.get_model(1234, "default") == long_name


@pytest.mark.asyncio
async def test_model_callback_with_stale_index_is_rejected(sample_settings, memory_manager):
    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "1"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=1234, user_id=1, message_id=1, text="")
    query = AsyncMock()
    query.data = "set_model:5"
    query.get_bot = MagicMock(return_value=mock_bot)
    update.callback_query = query

    await bot.handle_callback(update, MagicMock())

    assert memory_manager.get_model(1234, "default") == "default"
    mock_bot.edit_message_text.assert_not_called()
    query.answer.assert_awaited_once()


# ---------------------------------------------------------------- تست‌های رگرسیون


@pytest.mark.asyncio
async def test_cmd_id_shows_chat_and_user_ids(sample_settings, memory_manager):
    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"owner_user_ids": "222"}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=555, user_id=222, message_id=9, text="/id")
    update.effective_user.username = "ali"

    await bot.cmd_id(update, MagicMock())

    text = mock_bot.send_message.call_args[1]["text"]
    assert "`555`" in text
    assert "`222`" in text
    assert "@ali" in text
    assert "مالک" in text


@pytest.mark.asyncio
async def test_group_reply_without_bot_username_keeps_other_mentions(
    sample_settings, memory_manager
):
    from unittest.mock import patch

    from telegram import constants

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -100999
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = constants.ChatType.GROUP
    update.message.message_id = 5
    update.message.text = "@someone ببین این چیه؟"
    reply_msg = MagicMock()
    reply_msg.from_user.id = 9999
    update.message.reply_to_message = reply_msg
    update.message.entities = []

    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = ""  # ربات بدون نام کاربری؛ حالت حاشیه‌ای
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    captured: dict = {}

    async def fake_stream(**kwargs):
        captured["messages"] = kwargs["messages"]
        yield "پاسخ"

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_text_message(update, context)

    user_msg = captured["messages"][-1]["content"]
    # پیش از رفع باگ، الگوی «@\b» تمام منشن‌های متن را بدون @ می‌بلعید
    assert user_msg == "@someone ببین این چیه؟"


@pytest.mark.asyncio
async def test_stream_failure_without_partial_rolls_back_user_message(
    sample_settings, memory_manager
):
    from unittest.mock import patch

    from src.llm import OllamaConnectionError

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 611
    update, mock_bot = _private_update(chat_id=chat_id, user_id=42, message_id=3, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def broken_stream(**kwargs):
        raise OllamaConnectionError("سرور پایین است")
        yield ""  # pragma: no cover

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: broken_stream()):
        await bot.handle_text_message(update, context)

    # پرسش بی‌پاسخ نباید در حافظه بماند؛ وگرنه نوبت بعد با زمینهٔ آلوده ارسال می‌شد
    assert memory_manager.get_stats(chat_id)["messages_count"] == 0


@pytest.mark.asyncio
async def test_stream_failure_with_partial_saves_partial_as_assistant(
    sample_settings, memory_manager
):
    from unittest.mock import patch

    from src.llm import OllamaTimeoutError

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 612
    update, mock_bot = _private_update(chat_id=chat_id, user_id=42, message_id=3, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def broken_stream(**kwargs):
        yield "بخشی از پاسخ"
        raise OllamaTimeoutError("زمان تمام شد")

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: broken_stream()):
        await bot.handle_text_message(update, context)

    stats = memory_manager.get_stats(chat_id)
    # پاسخ ناقصی که کاربر دید باید به عنوان پیام دستیار ثبت شود
    assert stats["messages_count"] == 2
    history = memory_manager.get_history(chat_id)
    assert history[-1].role == "assistant"
    assert history[-1].content == "بخشی از پاسخ"


@pytest.mark.asyncio
async def test_send_retries_on_transient_network_error(
    sample_settings, memory_manager, monkeypatch
):
    from telegram.error import TimedOut

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update = MagicMock()
    update.effective_chat.id = 778
    mock_bot = AsyncMock()
    update.get_bot.return_value = mock_bot
    # قبلاً فقط RetryAfter تلاش دوباره داشت و TimedOut پیام را می‌بلعید
    mock_bot.send_message.side_effect = [TimedOut("timeout"), MagicMock()]

    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("src.telegram_bot.asyncio.sleep", fake_sleep)

    await bot._send_safe_message(update, "سلام")

    assert mock_bot.send_message.call_count == 2
    assert waits, "بین تلاش‌ها باید مکث کوتاه اعمال شود"


# ---------------------------------------------------------------- تست‌های قابلیت‌های سرگرمی


@pytest.mark.asyncio
async def test_cmd_joke_returns_joke_from_bank(sample_settings, memory_manager):
    from src.jokes import JOKES

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=808, user_id=99, message_id=1, text="/joke")

    await bot.cmd_joke(update, MagicMock())

    text = mock_bot.send_message.call_args[1]["text"]
    assert any(j in text for j in JOKES), "پاسخ /joke باید یکی از جوک‌های بانک باشد"


@pytest.mark.asyncio
async def test_cmd_joke_does_not_repeat_back_to_back(sample_settings, memory_manager):
    from src.jokes import JOKES

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    sent: list[str] = []
    for i in range(5):
        update, mock_bot = _private_update(chat_id=808, user_id=99, message_id=i, text="/joke")
        await bot.cmd_joke(update, MagicMock())
        text = mock_bot.send_message.call_args[1]["text"]
        sent.append(next(j for j in JOKES if j in text))
    # هیچ دو جوک پیاپی نباید یکسان باشند
    assert all(a != b for a, b in zip(sent, sent[1:]))


@pytest.mark.asyncio
async def test_cmd_reset_uses_funny_reply_bank(sample_settings, memory_manager):
    from src.telegram_bot import RESET_REPLIES

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=808, user_id=99, message_id=1, text="/new")

    await bot.cmd_reset(update, MagicMock())

    text = mock_bot.send_message.call_args[1]["text"]
    assert text in RESET_REPLIES


@pytest.mark.asyncio
async def test_group_mention_without_text_gets_funny_nudge(sample_settings, memory_manager):
    from src.telegram_bot import EMPTY_ADDRESS_REPLIES

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update = MagicMock()
    update.effective_chat.id = -100555
    update.effective_chat.type = "group"
    update.message.message_id = 42
    update.message.text = "@testbot"
    update.message.reply_to_message = None
    update.message.entities = []

    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = "testbot"
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    await bot.handle_text_message(update, context)

    sent_text = mock_bot.send_message.call_args[1]["text"]
    assert sent_text in EMPTY_ADDRESS_REPLIES
    # نباید چیزی به مدل ارسال شود
    mock_bot.edit_message_text.assert_not_called()


@pytest.mark.asyncio
async def test_stream_placeholder_is_one_of_funny_variants(sample_settings, memory_manager):
    from unittest.mock import patch

    from src.telegram_bot import THINKING_PLACEHOLDERS

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=808, user_id=99, message_id=1, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    placeholder = MagicMock()
    placeholder.message_id = 5
    mock_bot.send_message.return_value = placeholder

    async def fake_stream(**kwargs):
        yield "پاسخ"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_text_message(update, context)

    first_sent_text = mock_bot.send_message.call_args_list[0][1]["text"]
    assert first_sent_text in THINKING_PLACEHOLDERS


@pytest.mark.asyncio
async def test_messy_model_markdown_is_tidied_before_display_and_memory(
    sample_settings, memory_manager
):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 707
    update, mock_bot = _private_update(chat_id=chat_id, user_id=1, message_id=1, text="چطوری؟")
    context = MagicMock()
    context.bot = mock_bot

    async def messy_stream(**kwargs):
        yield "من همیشه خوب هستم، ممنون!\n\n\n  \n\nآیا سوالی دارید؟\n\n\n##"

    placeholder = MagicMock()
    placeholder.message_id = 3
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: messy_stream()):
        await bot.handle_text_message(update, context)

    expected = "من همیشه خوب هستم، ممنون!\n\nآیا سوالی دارید؟"
    edit_text = mock_bot.edit_message_text.call_args[1]["text"]
    assert edit_text == expected
    history = memory_manager.get_history(chat_id)
    assert history[-1].content == expected


# ============================================================ حافظهٔ ماندگار (/remember)
@pytest.mark.asyncio
async def test_cmd_remember_stores_fact(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=303, user_id=1, message_id=1, text="/remember")
    context = MagicMock()
    context.args = ["من", "برنامه‌نویس", "پایتون", "هستم"]

    await bot.cmd_remember(update, context)

    assert memory_manager.get_facts(303) == ["من برنامه‌نویس پایتون هستم"]
    sent = mock_bot.send_message.call_args[1]["text"]
    assert "ذخیره شد" in sent


@pytest.mark.asyncio
async def test_cmd_remember_duplicate_and_empty(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    memory_manager.add_fact(304, "تکراری")

    update, mock_bot = _private_update(
        chat_id=304, user_id=1, message_id=1, text="/remember تکراری"
    )
    context = MagicMock()
    context.args = ["تکراری"]
    await bot.cmd_remember(update, context)
    assert "قبلاً ذخیره شده" in mock_bot.send_message.call_args[1]["text"]

    update2, mock_bot2 = _private_update(chat_id=304, user_id=1, message_id=2, text="/remember")
    context2 = MagicMock()
    context2.args = []
    await bot.cmd_remember(update2, mock_bot2 and context2)
    assert "استفاده" in mock_bot2.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_cmd_memories_and_forget_flow(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    memory_manager.add_fact(305, "اول")
    memory_manager.add_fact(305, "دوم")

    update, mock_bot = _private_update(chat_id=305, user_id=1, message_id=1, text="/memories")
    await bot.cmd_memories(update, MagicMock())
    listed = mock_bot.send_message.call_args[1]["text"]
    assert "1. اول" in listed and "2. دوم" in listed

    update, mock_bot = _private_update(chat_id=305, user_id=1, message_id=2, text="/forget 1")
    context = MagicMock()
    context.args = ["1"]
    await bot.cmd_forget(update, context)
    assert memory_manager.get_facts(305) == ["دوم"]
    assert "حذف شد" in mock_bot.send_message.call_args[1]["text"]

    update, mock_bot = _private_update(chat_id=305, user_id=1, message_id=3, text="/forget 9")
    context = MagicMock()
    context.args = ["9"]
    await bot.cmd_forget(update, context)
    assert "پیدا نشد" in mock_bot.send_message.call_args[1]["text"]


# ============================================================ عکس و بینایی
def _photo_update(chat_id: int, user_id: int, message_id: int, caption: str | None):
    """آپدیت حاوی یک عکس (بزرگ‌ترین نسخه) با کپشن دلخواه."""
    from telegram import constants

    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = constants.ChatType.PRIVATE
    update.effective_user.id = user_id
    update.message.message_id = message_id
    update.message.caption = caption
    photo = MagicMock()
    photo.file_id = "photo-file-1"
    photo.file_size = 1024
    update.message.photo = [photo]

    mock_bot = AsyncMock()
    mock_bot.username = "testbot"
    mock_bot.id = 9999
    placeholder = MagicMock()
    placeholder.message_id = message_id + 100
    mock_bot.send_message.return_value = placeholder
    update.get_bot.return_value = mock_bot
    return update, mock_bot


@pytest.mark.asyncio
async def test_handle_photo_downloads_and_sends_to_vision_model(sample_settings, memory_manager):
    import base64
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"vision_model": "llava"}),
        memory=memory_manager,
    )
    chat_id = 404
    update, mock_bot = _photo_update(chat_id, 7, 1, "این چیه؟")

    fake_file = MagicMock()
    fake_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"fake-jpeg"))
    mock_bot.get_file = AsyncMock(return_value=fake_file)
    context = MagicMock()
    context.bot = mock_bot

    captured: dict = {}

    async def fake_stream(**kwargs):
        captured.update(kwargs)
        yield "این یک عکس تستی است."

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_photo(update, context)

    # تصویر base64 باید به آخرین پیام کاربر الصاق شده باشد
    last_user = captured["messages"][-1]
    assert last_user["role"] == "user"
    assert base64.b64decode(last_user["images"][0]) == b"fake-jpeg"
    # مدل بیناییِ تنظیم‌شده بر مدل پیش‌فرض اولویت دارد
    assert captured["model"] == "llava"
    edit_text = mock_bot.edit_message_text.call_args[1]["text"]
    assert "عکس تستی" in edit_text


@pytest.mark.asyncio
async def test_handle_photo_caption_defaults_to_description_prompt(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _photo_update(405, 7, 1, None)

    fake_file = MagicMock()
    fake_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"x"))
    mock_bot.get_file = AsyncMock(return_value=fake_file)
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "توصیف عکس"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_photo(update, context)

    roles = [m.role for m in memory_manager.get_or_create_session(405).messages]
    assert roles == ["user", "assistant"]
    assert memory_manager.get_or_create_session(405).messages[0].content


# ============================================================ ری‌اکشن زنده
@pytest.mark.asyncio
async def test_react_applies_eyes_and_check_on_success(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=505, user_id=1, message_id=5, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "سلام!"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_text_message(update, context)

    reactions = [
        call.kwargs["reaction"][0] for call in mock_bot.set_message_reaction.await_args_list
    ]
    assert len(reactions) == 2
    assert reactions[0] in {"👀", "🤔", "💡", "😮"}
    assert reactions[1] in {"👍", "❤️", "🔥", "😂", "🎉", "🙏"}
    assert reactions[0] != reactions[1]


@pytest.mark.asyncio
async def test_react_never_breaks_the_flow(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=506, user_id=1, message_id=6, text="سلام")
    mock_bot.set_message_reaction = AsyncMock(side_effect=RuntimeError("no reactions here"))
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "سلام!"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_text_message(update, context)

    # خطای ری‌اکشن نباید مانع ارسال پاسخ شود
    assert "سلام!" in mock_bot.edit_message_text.call_args[1]["text"]


# ============================================================ آمار سرعت توکن
def test_tokens_per_sec_from_ollama_meta():
    from src.telegram_bot import TelegramLLMBot

    meta = {"eval_count": 100, "eval_duration": 2_000_000_000}
    assert TelegramLLMBot._tokens_per_sec(meta, elapsed=99) == pytest.approx(50.0)


def test_tokens_per_sec_falls_back_to_wall_clock():
    from src.telegram_bot import TelegramLLMBot

    assert TelegramLLMBot._tokens_per_sec({"eval_count": 40}, elapsed=4.0) == pytest.approx(10.0)
    assert TelegramLLMBot._tokens_per_sec({}, elapsed=1.0) == 0.0
    assert TelegramLLMBot._tokens_per_sec({"eval_count": 0}, elapsed=1.0) == 0.0


@pytest.mark.asyncio
async def test_speed_footer_shown_when_stats_enabled(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"show_speed_stats": True}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=507, user_id=1, message_id=7, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        kwargs["meta"]["eval_count"] = 60
        kwargs["meta"]["eval_duration"] = 1_000_000_000
        yield "پاسخ کامل"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_text_message(update, context)

    final_text = mock_bot.edit_message_text.call_args[1]["text"]
    assert "توکن بر ثانیه" in final_text
    assert "60.0" in final_text
    # امضای سرعت نباید در حافظه ذخیره شود
    history = memory_manager.get_history(507)
    assert "توکن بر ثانیه" not in history[-1].content


@pytest.mark.asyncio
async def test_speed_footer_hidden_when_disabled(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"show_speed_stats": False}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=508, user_id=1, message_id=8, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        kwargs["meta"]["eval_count"] = 60
        yield "پاسخ"

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_text_message(update, context)

    assert "توکن بر ثانیه" not in mock_bot.edit_message_text.call_args[1]["text"]


# ============================================================ مزاج (/mood)
@pytest.mark.asyncio
async def test_cmd_mood_lists_and_sets(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)

    # بدون آرگومان: فهرست مزاج‌ها
    update, mock_bot = _private_update(chat_id=701, user_id=1, message_id=1, text="/mood")
    context = MagicMock()
    context.args = []
    await bot.cmd_mood(update, context)
    listed = mock_bot.send_message.call_args[1]["text"]
    assert "حالت‌های مزاج" in listed and "poetic" in listed

    # تنظیم مزاج با شناسه
    update, mock_bot = _private_update(chat_id=701, user_id=1, message_id=2, text="/mood poetic")
    context = MagicMock()
    context.args = ["poetic"]
    await bot.cmd_mood(update, context)
    assert memory_manager.get_mood(701) == "poetic"
    assert "شاعرانه" in mock_bot.send_message.call_args[1]["text"]

    # خاموش‌کردن
    update, mock_bot = _private_update(chat_id=701, user_id=1, message_id=3, text="/mood none")
    context = MagicMock()
    context.args = ["none"]
    await bot.cmd_mood(update, context)
    assert memory_manager.get_mood(701) == "none"
    assert "خاموش" in mock_bot.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_cmd_mood_random_and_invalid(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)

    update, mock_bot = _private_update(chat_id=702, user_id=1, message_id=1, text="/mood random")
    context = MagicMock()
    context.args = ["random"]
    await bot.cmd_mood(update, context)
    assert memory_manager.get_mood(702) != "none"

    update, mock_bot = _private_update(chat_id=702, user_id=1, message_id=2, text="/mood bogus")
    context = MagicMock()
    context.args = ["bogus"]
    await bot.cmd_mood(update, context)
    assert "وجود ندارد" in mock_bot.send_message.call_args[1]["text"]


# ============================================================ صدا (/tts و پیام صوتی)
@pytest.mark.asyncio
async def test_cmd_tts_without_args_shows_usage(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=703, user_id=1, message_id=1, text="/tts")
    context = MagicMock()
    context.args = []

    await bot.cmd_tts(update, context)

    sent = mock_bot.send_message.call_args[1]["text"]
    assert "/tts" in sent
    mock_bot.send_voice.assert_not_called()


@pytest.mark.asyncio
async def test_cmd_tts_success_sends_voice(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=704, user_id=1, message_id=1, text="/tts سلام")
    context = MagicMock()
    context.args = ["سلام"]
    context.bot = mock_bot

    with patch("src.telegram_bot.synthesize_speech", AsyncMock(return_value=b"OGG")) as tts:
        await bot.cmd_tts(update, context)

    tts.assert_awaited_once()
    assert tts.await_args.kwargs["text"] == "سلام"
    mock_bot.send_voice.assert_called_once()
    assert mock_bot.send_voice.call_args[1]["chat_id"] == 704


@pytest.mark.asyncio
async def test_handle_voice_replies_with_voice_note(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=711, user_id=1, message_id=1, text="")
    update.message.voice.file_id = "voice-1"
    telegram_file = MagicMock()
    telegram_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"ogg"))
    mock_bot.get_file = AsyncMock(return_value=telegram_file)
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "سلام! این **پاسخ صوتی** است."

    with (
        patch("src.telegram_bot.transcribe_audio", AsyncMock(return_value="سلام")),
        patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream()),
        patch("src.telegram_bot.synthesize_speech", AsyncMock(return_value=b"OGG")) as tts,
    ):
        await bot.handle_voice(update, context)

    tts.assert_awaited_once()
    # نشانه‌های Markdown نباید در متنی که خوانده می‌شود بمانند
    assert "**" not in tts.await_args.kwargs["text"]
    mock_bot.send_voice.assert_awaited_once()
    assert mock_bot.send_voice.call_args[1]["chat_id"] == 711


@pytest.mark.asyncio
async def test_handle_voice_transcription_error_shows_hint(sample_settings, memory_manager):
    from unittest.mock import patch

    from src.audio import AudioError

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=705, user_id=1, message_id=1, text="")
    update.message.voice.file_id = "voice-1"
    update.message.caption = None
    telegram_file = MagicMock()
    telegram_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"ogg"))
    mock_bot.get_file = AsyncMock(return_value=telegram_file)
    context = MagicMock()
    context.bot = mock_bot

    with patch(
        "src.telegram_bot.transcribe_audio",
        AsyncMock(side_effect=AudioError("خواندن فایل صوتی ممکن نبود.")),
    ):
        await bot.handle_voice(update, context)

    sent = mock_bot.send_message.call_args[1]["text"]
    assert "خواندن فایل صوتی" in sent
    # وقتی گفتار به متن تبدیل نشد نباید چیزی به مدل فرستاده شود
    assert memory_manager.get_history(705) == []


# ============================================================ پایگاه دانش (/recall, /knowledge)
@pytest.mark.asyncio
async def test_cmd_recall_empty_kb_shows_hint(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update, mock_bot = _private_update(chat_id=706, user_id=1, message_id=1, text="/recall چیزی")
    context = MagicMock()
    context.args = ["چیزی"]

    await bot.cmd_recall(update, context)

    assert "خالی است" in mock_bot.send_message.call_args[1]["text"]


@pytest.mark.asyncio
async def test_cmd_recall_with_kb_injects_context_without_polluting_memory(
    sample_settings, memory_manager
):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 707
    bot.knowledge.get(chat_id).add_text(
        "داکر پلتفرم کانتینرهاست و compose سرویس‌ها را مدیریت می‌کند.", "داکر-راهنما"
    )

    update, mock_bot = _private_update(
        chat_id=chat_id, user_id=1, message_id=1, text="/recall داکر چیست؟"
    )
    context = MagicMock()
    context.args = ["داکر", "چیست؟"]
    context.bot = mock_bot

    captured: dict = {}

    async def fake_stream(**kwargs):
        captured.update(kwargs)
        yield "داکر یک پلتفرم کانتینری است."

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.cmd_recall(update, context)

    # زمینهٔ بازیابی‌شده باید پیام سیستمی میانی باشد
    messages = captured["messages"]
    assert messages[1]["role"] == "system"
    assert "کانتینر" in messages[1]["content"]
    # پیام کاربر در حافظه باید پرسشِ خام باشد (بدون آلودگی به زمینه)
    history = memory_manager.get_history(chat_id)
    assert history[0].content == "داکر چیست؟"


@pytest.mark.asyncio
async def test_handle_document_indexes_into_knowledge(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 708
    update, mock_bot = _private_update(chat_id=chat_id, user_id=1, message_id=1, text="")
    update.message.document.file_name = "notes.md"
    update.message.document.file_size = 12
    update.message.document.file_id = "file-9"
    update.message.caption = None
    update.message.entities = []
    update.message.caption_entities = []
    telegram_file = MagicMock()
    telegram_file.download_as_bytearray = AsyncMock(
        return_value=bytearray("پایتون زبان محبوب داده است.".encode())
    )
    mock_bot.get_file = AsyncMock(return_value=telegram_file)
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "خواندم."

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)):
        await bot.handle_document(update, context)

    kb = bot.knowledge.get(chat_id)
    assert len(kb) >= 1
    hits = kb.search("زبان محبوب داده", k=1)
    assert hits and hits[0][0].source == "notes.md"


@pytest.mark.asyncio
async def test_cmd_knowledge_shows_sources_and_clears(sample_settings, memory_manager):
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 709
    bot.knowledge.get(chat_id).add_text("متن آزمایشی دانش.", "سند-آزمایش")

    update, mock_bot = _private_update(chat_id=chat_id, user_id=1, message_id=1, text="/knowledge")
    context = MagicMock()
    context.args = []
    await bot.cmd_knowledge(update, context)
    assert "پایگاه دانش" in mock_bot.send_message.call_args[1]["text"]
    assert "سند-آزمایش" in mock_bot.send_message.call_args[1]["text"]

    update, mock_bot = _private_update(
        chat_id=chat_id, user_id=1, message_id=2, text="/knowledge clear"
    )
    context = MagicMock()
    context.args = ["clear"]
    await bot.cmd_knowledge(update, context)
    assert len(bot.knowledge.get(chat_id)) == 0


# ============================================================ خلاصه‌سازی خودکار
@pytest.mark.asyncio
async def test_auto_summarize_triggers_after_successful_stream(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"auto_summarize": True}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=710, user_id=1, message_id=1, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "سلام!"

    with (
        patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)),
        patch("src.telegram_bot.summarize_conversation", AsyncMock(return_value=None)) as mock_sum,
    ):
        await bot.handle_text_message(update, context)

    # پس از پاسخ موفق، خلاصه‌سازی باید یک‌بار بررسی شود
    mock_sum.assert_awaited_once()
    assert mock_sum.await_args[0][1] == 710


@pytest.mark.asyncio
async def test_auto_summarize_can_be_disabled(sample_settings, memory_manager):
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"auto_summarize": False}),
        memory=memory_manager,
    )
    update, mock_bot = _private_update(chat_id=711, user_id=1, message_id=1, text="سلام")
    context = MagicMock()
    context.bot = mock_bot

    async def fake_stream(**kwargs):
        yield "سلام!"

    with (
        patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: fake_stream(**k)),
        patch("src.telegram_bot.summarize_conversation", AsyncMock()) as mock_sum,
    ):
        await bot.handle_text_message(update, context)

    mock_sum.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_summarize_llm_timeout_is_not_capped(sample_settings, memory_manager):
    """خلاصه‌سازی تلگرام سقف ۲۰ ثانیه‌ای ندارد و همان LLM_TIMEOUT را می‌دهد."""
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"llm_timeout": 0}),
        memory=memory_manager,
    )
    captured: dict = {}

    async def fake_summary(*args, **kwargs):
        await kwargs["llm_summarize"]("کاربر: سلام")
        return None

    async def fake_llm(transcript, **kwargs):
        captured.update(kwargs)
        return "خلاصه"

    with (
        patch("src.telegram_bot.summarize_conversation", side_effect=fake_summary),
        patch("src.telegram_bot.llm_summarize_with", fake_llm),
    ):
        await bot._maybe_summarize(720)

    assert captured["timeout"] == 0


# ------------------------------------------------- پایدارسازی جریان پاسخ و تحویل پیام


def _group_update_mock(chat_id: int, message_id: int, text: str):
    """ایجاد آپدیت گروهی با منشن ربات (شبیه‌سازی پیام «@testbot سلام»)."""
    from telegram import constants

    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = constants.ChatType.SUPERGROUP
    update.message.message_id = message_id
    update.message.text = text
    update.message.reply_to_message = None
    update.message.entities = []
    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = "testbot"
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot
    return update, context, mock_bot


@pytest.mark.asyncio
async def test_stream_stall_timeout_aborts_and_releases_chat(sample_settings, memory_manager):
    """اگر مدل میانی استریم از پاسخ محروم شود، چت روی «در حال فکر کردن» گیر نمی‌کند:
    جریان با خطا متوقف می‌شود، پاسخ ناقص+خطا تحویل می‌رسد و قفل چت آزاد می‌ماند."""
    import asyncio
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"stream_stall_timeout": 0.2}),
        memory=memory_manager,
    )
    chat_id = -100777
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def stalled_stream(**kwargs):
        yield "بخشی از پاسخ"
        await asyncio.sleep(3600)  # مدل هرگز تکهٔ بعدی را تحویل نمی‌دهد

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: stalled_stream()):
        # اگر watchdog کار نکند، این wait_for تایم‌اوت می‌شود و تست شکست می‌خورد
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    # تایپینگ واقعاً نشان داده شد و با پایان پردازش متوقف گردید
    assert mock_bot.send_chat_action.await_count >= 1
    # خطای مهلت، همراه با پاسخ ناقصِ حفظ‌شده، روی پیام پیش‌نمایش نشست
    edit_texts = [c[1]["text"] for c in mock_bot.edit_message_text.call_args_list]
    assert any("پاسخ ناقص ماند" in t and "متوقف شد" in t for t in edit_texts)

    # قفل چت آزاد است: پیام دوم همان چت بدون گیرکردن پردازش می‌شود
    update2, context2, mock_bot2 = _group_update_mock(chat_id, 43, "@testbot باز هم سلام")

    async def ok_stream(**kwargs):
        yield "پاسخ دوم"

    placeholder2 = MagicMock()
    placeholder2.message_id = 88
    mock_bot2.send_message.return_value = placeholder2
    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: ok_stream()):
        await asyncio.wait_for(bot.handle_text_message(update2, context2), timeout=10)
    edit_texts2 = [c[1]["text"] for c in mock_bot2.edit_message_text.call_args_list]
    assert any("پاسخ دوم" in t for t in edit_texts2)


@pytest.mark.asyncio
async def test_stream_stall_watchdog_disabled_by_default(sample_settings, memory_manager):
    """با STREAM_STALL_TIMEOUT=0 نگهبان سکوت خاموش است: مدل کند هم بدون خطا
    پاسخ کامل می‌دهد و کاربر پیام «مهلت به پایان رسید» نمی‌بیند."""
    import asyncio
    from unittest.mock import patch

    assert sample_settings.stream_stall_timeout == 0
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -100999
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def slow_stream(**kwargs):
        # مکث بلندتر از نگهبان قدیمی، تا معلوم شود هیچ مهلتی اعمال نمی‌شود
        await asyncio.sleep(0.4)
        yield "پاسخ کامل"

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: slow_stream()):
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    edit_texts = [c[1]["text"] for c in mock_bot.edit_message_text.call_args_list]
    assert any("پاسخ کامل" in t for t in edit_texts)
    assert not any("مهلت" in t for t in edit_texts)


@pytest.mark.asyncio
async def test_slow_first_token_is_not_aborted_by_stall_watchdog(sample_settings, memory_manager):
    """نگهبان سکوت فقط پس از نخستین تکه فعال می‌شود: بارگذاری کند مدل (بی‌خروجیِ
    طولانی در آغاز) نباید پاسخ سالم را با خطای مهلت قطع کند."""
    import asyncio
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(update={"stream_stall_timeout": 0.2}),
        memory=memory_manager,
    )
    chat_id = -100666
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def slow_start_stream(**kwargs):
        # مکث آغازین بلندتر از نگهبان سکوت (0.2 ثانیه) = بارگذاری مدل در رم
        await asyncio.sleep(0.6)
        yield "پاسخ کامل"

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: slow_start_stream()):
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    edit_texts = [c[1]["text"] for c in mock_bot.edit_message_text.call_args_list]
    assert any("پاسخ کامل" in t for t in edit_texts)
    assert not any("مهلت" in t for t in edit_texts)


@pytest.mark.asyncio
async def test_first_token_timeout_aborts_silent_model(sample_settings, memory_manager):
    """اگر مدل پس از درخواست هیچ تکه‌ای نفرستد (بارگذاری گیر کرده یا مدل مرده)،
    ربات پس از مهلت نخستین تکه با خطای روشن پاسخ می‌دهد و بی‌پاسخ نمی‌ماند."""
    import asyncio
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(
            update={"stream_stall_timeout": 30, "stream_first_token_timeout": 0.2}
        ),
        memory=memory_manager,
    )
    chat_id = -100555
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def silent_stream(**kwargs):
        await asyncio.sleep(3600)  # هیچ تکه‌ای هرگز نمی‌رسد
        yield "هرگز"

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: silent_stream()):
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    edit_texts = [c[1]["text"] for c in mock_bot.edit_message_text.call_args_list]
    assert any("هیچ تکه‌ای از پاسخ" in t for t in edit_texts)


@pytest.mark.asyncio
async def test_stream_total_timeout_aborts_crawling_stream(sample_settings, memory_manager):
    """جریانِ بسیار کند که مدام تکهٔ کوچک می‌فرستد هم باید سرانجام متوقف شود
    (سقف کل زمان)، تا تایپینگ بی‌پایان نشود."""
    import asyncio
    from unittest.mock import patch

    bot = TelegramLLMBot(
        settings=sample_settings.model_copy(
            update={"stream_stall_timeout": 30, "stream_total_timeout": 0.3}
        ),
        memory=memory_manager,
    )
    chat_id = -100888
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def crawling_stream(**kwargs):
        while True:
            yield "تکه "
            await asyncio.sleep(0.05)

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: crawling_stream()):
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    edit_texts = [c[1]["text"] for c in mock_bot.edit_message_text.call_args_list]
    assert any("متوقف شد" in t for t in edit_texts)


@pytest.mark.asyncio
async def test_final_edit_failure_falls_back_to_new_message(sample_settings, memory_manager):
    """اگر ویرایش پیام پیش‌نمایش شکست بخورد (مثلاً ربات از چت بیرون رفته)،
    متن نهایی به‌صورت پیام جدید ارسال می‌شود؛ کاربر هرگز بی‌پاسخ نمی‌ماند."""
    import asyncio
    from unittest.mock import patch

    from telegram.error import BadRequest

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -100999
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def ok_stream(**kwargs):
        yield "پاسخ نهایی"

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder
    # هر ویرایشی (پیش‌نمایش و نهایی) با خطای غیر‌از‌نور‌خورده شکست می‌خورد
    mock_bot.edit_message_text.side_effect = BadRequest("Forbidden: bot was blocked")

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: ok_stream()):
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    # یک پیام پیش‌نمایش + یک پیام جدیدِ حاوی پاسخ نهایی
    assert mock_bot.send_message.call_count == 2
    sent_texts = [c[1]["text"] for c in mock_bot.send_message.call_args_list]
    assert any("پاسخ نهایی" in t for t in sent_texts)


@pytest.mark.asyncio
async def test_error_edit_failure_sends_error_as_new_message(sample_settings, memory_manager):
    """در مسیر خطا هم اگر ویرایش شکست بخورد، متن خطا با پیام جدید می‌رسد."""
    import asyncio
    from unittest.mock import patch

    from telegram.error import BadRequest

    from src.llm import OllamaConnectionError

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -100111
    update, context, mock_bot = _group_update_mock(chat_id, 42, "@testbot سلام")

    async def broken_stream(**kwargs):
        yield "تکه‌ای از پاسخ"
        raise OllamaConnectionError("اتصال برقرار نشد")

    placeholder = MagicMock()
    placeholder.message_id = 77
    mock_bot.send_message.return_value = placeholder
    mock_bot.edit_message_text.side_effect = BadRequest("Forbidden: bot was blocked")

    with patch("src.telegram_bot.stream_generate", side_effect=lambda *a, **k: broken_stream()):
        await asyncio.wait_for(bot.handle_text_message(update, context), timeout=10)

    sent_texts = [c[1]["text"] for c in mock_bot.send_message.call_args_list]
    # پیش‌نمایش + پیام جایگزینِ حاوی پاسخ ناقص و توضیح خطا
    assert any("پاسخ ناقص ماند" in t for t in sent_texts)


@pytest.mark.asyncio
async def test_edit_message_safe_reports_delivery(sample_settings, memory_manager):
    """قرارداد _edit_message_safe: True یعنی متن قطعاً نمایش داده شده است."""
    from telegram.error import BadRequest

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    mock_bot = AsyncMock()

    # ویرایش موفق → True
    assert await bot._edit_message_safe(mock_bot, 1, 2, "متن") is True

    # «تغییر نکرده» یعنی متن قبلاً همان است → تحویل شده → True
    mock_bot.edit_message_text.side_effect = BadRequest("Message is not modified")
    assert await bot._edit_message_safe(mock_bot, 1, 2, "متن") is True

    # شکست واقعی (حتی بعد از تلاش ساده) → False تا فراخوان پیام جدید بفرستد
    mock_bot.edit_message_text.side_effect = BadRequest("Forbidden: bot was blocked")
    assert await bot._edit_message_safe(mock_bot, 1, 2, "متن") is False


@pytest.mark.asyncio
async def test_call_with_retry_does_not_retry_bad_request(sample_settings, memory_manager):
    """خطای دائمی API نباید تلاش مجدد بشود؛ فقط قطعی موقت شبکه/تایم‌اوت.

    نکتهٔ حیاتی: در PTB کلاس BadRequest زیرکلاس NetworkError است؛ اگر
    _call_with_retry آن را «موقت» تلقی کند، هر پیام ناموفق ۳ بار با تأخیر
    تکرار می‌شود و تحویل پاسخ در گروه‌ها عقب می‌افتد یا گم می‌شود.
    """
    from unittest.mock import patch

    from telegram.error import BadRequest, TimedOut

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)

    # BadRequest → یک بار فراخوانی و پایان (بدون تلاش مجدد)
    mock_method = AsyncMock(side_effect=BadRequest("Bad Request: reply message not found"))
    with pytest.raises(BadRequest):
        await bot._call_with_retry(mock_method, chat_id=1)
    assert mock_method.call_count == 1

    # TimedOut (قطعی موقت) → به اندازهٔ MAX_SEND_ATTEMPTS بار تلاش، بدون خواب واقعی
    mock_method2 = AsyncMock(side_effect=TimedOut("timed out"))
    with patch("asyncio.sleep", new=AsyncMock()) as mock_sleep:
        with pytest.raises(TimedOut):
            await bot._call_with_retry(mock_method2, chat_id=1)
    assert mock_method2.call_count == 3
    assert mock_sleep.await_count == 2  # فقط دو بار صبر بین تلاش‌ها


@pytest.mark.asyncio
async def test_send_safe_message_drops_dead_reply_target(sample_settings, memory_manager):
    """اگر پیام مرجع حذف شده باشد (خطای reply)، ارسال ساده بدون ریپلای
    انجام می‌شود تا پاسخ در گروه گم نشود."""
    from telegram.error import BadRequest

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    update = MagicMock()
    update.effective_chat.id = -100222
    mock_bot = AsyncMock()
    update.get_bot.return_value = mock_bot
    # تلاش Markdown با خطای «پیام مرجع یافت نشد» شکست می‌خورد…
    mock_bot.send_message.side_effect = [
        BadRequest("Bad Request: reply message not found"),
        MagicMock(),  # …و ارسال ساده بدون ریپلای موفق می‌شود
    ]

    await bot._send_safe_message(update, "پاسخ", reply_to_message_id=55)

    assert mock_bot.send_message.call_count == 2
    second_kwargs = mock_bot.send_message.call_args_list[1][1]
    assert second_kwargs["reply_to_message_id"] is None
    assert second_kwargs["parse_mode"] is None
