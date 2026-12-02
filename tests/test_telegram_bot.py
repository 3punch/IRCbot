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
    assert "حافظه گفتگو با موفقیت پاک شد" in sent_text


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
    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = 1234
    update = MagicMock()
    update.effective_chat.id = chat_id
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
async def test_group_message_ignored_without_tag(sample_settings, memory_manager):
    from telegram import constants

    bot = TelegramLLMBot(settings=sample_settings, memory=memory_manager)
    chat_id = -1001234567

    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_chat.type = constants.ChatType.GROUP
    update.message.text = "سلام بچه‌ها امروز هوا چطوره؟"
    update.message.reply_to_message = None
    update.message.entities = []

    mock_bot = AsyncMock()
    mock_bot.id = 9999
    mock_bot.username = "testbot"
    update.get_bot.return_value = mock_bot
    context = MagicMock()
    context.bot = mock_bot

    await bot.handle_text_message(update, context)

    # Bot should NOT send any message because it was not tagged
    mock_bot.send_message.assert_not_called()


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
