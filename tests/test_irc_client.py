import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from src.irc_client import IRCClient


class FakeReader:
    """خوانندهٔ ساختگی سوکت که تکه‌های آماده را یکی‌یکی برمی‌گرداند."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self._ready = asyncio.Event()

    def feed(self, chunk: bytes) -> None:
        """تکهٔ تازه را مثل رسیدن داده روی سوکت در دسترس می‌گذارد."""
        self.chunks.append(chunk)
        self._ready.set()

    async def read(self, _size: int) -> bytes:
        while not self.chunks:
            self._ready.clear()
            await self._ready.wait()
        return self.chunks.pop(0)


class FakeWriter:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, data: bytes) -> None:
        self.lines.extend(data.decode().split("\r\n")[:-1])

    async def drain(self) -> None:
        pass

    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


async def wait_until(predicate, timeout: float = 2.0) -> None:
    """انتظار تا برقرارشدن یک شرط، بدون خوابیدن قطعی."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("شرط مورد انتظار در زمان مقرر برقرار نشد")


@pytest.mark.asyncio
async def test_irc_ping_pong(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client._send = AsyncMock()

    await client._handle_line("PING :server.libera.chat")
    client._send.assert_called_once_with("PONG :server.libera.chat")


@pytest.mark.asyncio
async def test_irc_privmsg_reset(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()

    # User sends '!reset' to the bot in PM
    sender = "testuser"
    line = f":{sender}!user@host PRIVMSG {sample_settings.irc_nickname} :!reset"
    await client._handle_line(line)

    client.send_privmsg.assert_called_once()
    args = client.send_privmsg.call_args[0]
    assert args[0] == sender
    assert "حافظه مکالمه پاک شد" in args[1]


@pytest.mark.asyncio
async def test_irc_privmsg_chat(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()

    sender = "alice"
    line = f":{sender}!user@host PRIVMSG #ai-chat :{sample_settings.irc_nickname}: سلام"

    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = ("درود بر شما!", None, {})
        await client._handle_line(line)

        mock_gen.assert_called_once()
        client.send_privmsg.assert_called_once_with("#ai-chat", "alice: درود بر شما!")


def test_irc_chat_id_is_deterministic_and_case_insensitive(sample_settings, memory_manager):
    # مقدار ثابت باید بین اجراهای مختلف فرآیند یکسان بماند (برخلاف هش داخلی پایتون)
    assert IRCClient._chat_id_for("Alice") == IRCClient._chat_id_for("alice")
    assert IRCClient._chat_id_for("alice") == 663665735


@pytest.mark.asyncio
async def test_irc_mention_is_case_insensitive(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()

    line = ":alice!user@host PRIVMSG #ai-chat :ircaibot سلام"

    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = ("درود!", None, {})
        await client._handle_line(line)

    mock_gen.assert_called_once()
    client.send_privmsg.assert_called_once_with("#ai-chat", "alice: درود!")


@pytest.mark.asyncio
async def test_irc_mention_requires_exact_nick(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()

    # نام کاربری دیگری که فقط با نام ربات شروع می‌شود نباید منشن حساب شود
    line = f":alice!user@host PRIVMSG #ai-chat :{sample_settings.irc_nickname}2 سلام"
    await client._handle_line(line)

    client.send_privmsg.assert_not_called()


@pytest.mark.asyncio
async def test_irc_ignores_own_messages(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()

    nick = sample_settings.irc_nickname
    await client._handle_line(f":{nick}!bot@host PRIVMSG #ai-chat :{nick}: سلام")

    client.send_privmsg.assert_not_called()


@pytest.mark.asyncio
async def test_irc_reconnects_with_exponential_backoff(
    sample_settings, memory_manager, monkeypatch
):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    attempts = 0

    async def fake_connect_once() -> float:
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            client._stopped = True
        return 0.0  # اتصال برقرار نشد

    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(client, "_connect_once", fake_connect_once)
    monkeypatch.setattr("src.irc_client.asyncio.sleep", fake_sleep)

    await client.connect_and_run()

    assert attempts == 3
    # backoff دو برابر می‌شود تا به سقف برسد
    assert delays == [5.0, 10.0]


@pytest.mark.asyncio
async def test_irc_backoff_resets_after_stable_connection(
    sample_settings, memory_manager, monkeypatch
):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    durations = [None, 120.0, None, None]
    attempts = 0

    async def fake_connect_once() -> float:
        nonlocal attempts
        duration = durations[attempts]
        attempts += 1
        if attempts == len(durations):
            client._stopped = True
        if duration is None:
            raise ConnectionRefusedError("تست")
        return duration

    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(client, "_connect_once", fake_connect_once)
    monkeypatch.setattr("src.irc_client.asyncio.sleep", fake_sleep)

    await client.connect_and_run()

    # بدون اتصال پایدار انتظار می‌رفت [5, 10, 20] باشد؛ پس از اتصال ۱۲۰ ثانیه‌ای
    # تأخیر به مقدار اولیه برگشته است (خط سوم باید ۵ باشد)
    assert delays == [5.0, 5.0, 10.0]


@pytest.mark.asyncio
async def test_irc_connect_and_run_stops_after_close(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    calls: list[int] = []

    async def fake_connect_once() -> float:
        calls.append(1)
        return 0.0

    client._connect_once = fake_connect_once

    await client.close()
    await client.connect_and_run()

    assert calls == []


@pytest.mark.parametrize("use_tls", [True, False])
@pytest.mark.asyncio
async def test_irc_connection_uses_tls_only_when_enabled(
    use_tls, sample_settings, memory_manager, monkeypatch
):
    client = IRCClient(
        settings=sample_settings.model_copy(update={"irc_use_tls": use_tls}),
        memory=memory_manager,
    )
    captured: dict[str, object] = {}

    async def fake_open_connection(host, port, **kwargs):
        captured["ssl"] = kwargs.get("ssl")
        raise ConnectionRefusedError("تست")

    monkeypatch.setattr("src.irc_client.asyncio.open_connection", fake_open_connection)

    with pytest.raises(ConnectionRefusedError):
        await client._connect_once()

    assert (captured["ssl"] is not None) is use_tls


@pytest.mark.asyncio
async def test_irc_answers_ping_while_llm_call_is_pending(
    sample_settings, memory_manager, monkeypatch
):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    reader, writer = FakeReader(), FakeWriter()
    monkeypatch.setattr(
        "src.irc_client.asyncio.open_connection",
        AsyncMock(return_value=(reader, writer)),
    )

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_generate(**_kwargs):
        started.set()
        await release.wait()
        return ("پاسخ", None, {})

    monkeypatch.setattr("src.irc_client.chat_generate", slow_generate)

    nick = sample_settings.irc_nickname
    reader.feed(f":alice!user@host PRIVMSG #ai-chat :{nick} سلام\r\n".encode())
    task = asyncio.create_task(client._connect_once())
    await asyncio.wait_for(started.wait(), 2)

    # در حالی که LLM هنوز پاسخ نداده، PING باید همان لحظه جواب بگیرد
    reader.feed(b"PING :server.libera.chat\r\n")
    await wait_until(lambda: "PONG :server.libera.chat" in writer.lines)
    assert not release.is_set()

    release.set()
    await wait_until(lambda: any("alice: پاسخ" in line for line in writer.lines))

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_irc_processes_queued_lines_in_order(sample_settings, memory_manager, monkeypatch):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    handled: list[str] = []

    async def fake_handle(line: str) -> None:
        handled.append(line)
        await asyncio.sleep(0)

    monkeypatch.setattr(client, "_handle_line", fake_handle)
    pending: asyncio.Queue[str] = asyncio.Queue()
    for line in ("one", "two", "three"):
        pending.put_nowait(line)

    worker = asyncio.create_task(client._process_lines(pending))
    await wait_until(lambda: len(handled) == 3)
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker

    assert handled == ["one", "two", "three"]


@pytest.mark.asyncio
async def test_irc_processor_survives_failing_line(sample_settings, memory_manager, monkeypatch):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    handled: list[str] = []

    async def fake_handle(line: str) -> None:
        handled.append(line)
        if line == "bad":
            raise ValueError("خرابی عمدی")

    monkeypatch.setattr(client, "_handle_line", fake_handle)
    pending: asyncio.Queue[str] = asyncio.Queue()
    for line in ("bad", "good"):
        pending.put_nowait(line)

    worker = asyncio.create_task(client._process_lines(pending))
    await wait_until(lambda: handled == ["bad", "good"])
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker


def _payload(line: str) -> str:
    """متن پیام را از یک خط خروجی PRIVMSG جدا می‌کند."""
    return line.split(" :", 1)[1]


@pytest.mark.asyncio
async def test_privmsg_keeps_every_line_within_irc_byte_limit(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.SEND_DELAY = 0
    client._send = AsyncMock()

    message = "سلام دنیا " * 100  # متن فارسی: هر کاراکتر ۲ بایت
    await client.send_privmsg("#ai-chat", message)

    sent = [call.args[0] for call in client._send.call_args_list]
    assert len(sent) > 1
    # سقف واقعی شامل CRLF و پیشوند است، نه فقط متن
    assert all(len(f"{line}\r\n".encode()) <= 512 for line in sent)
    # هیچ کاراکتر فارسی نباید بین دو خط نصف شده باشد
    assert all("\ufffd" not in _payload(line) for line in sent)
    assert "".join(_payload(line) for line in sent) == message.strip()


@pytest.mark.asyncio
async def test_privmsg_line_budget_accounts_for_target_name(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.SEND_DELAY = 0
    client._send = AsyncMock()
    message = "x" * 2000

    await client.send_privmsg("#a", message)
    short_payload = max(len(_payload(c.args[0]).encode()) for c in client._send.call_args_list)
    assert all(len(f"{c.args[0]}\r\n".encode()) <= 512 for c in client._send.call_args_list)

    client._send.reset_mock()
    long_target = "#" + "y" * 100
    await client.send_privmsg(long_target, message)
    long_payload = max(len(_payload(c.args[0]).encode()) for c in client._send.call_args_list)

    # target بلندتر جای کمتری برای متن می‌گذارد، ولی هر دو زیر سقف می‌مانند
    assert long_payload < short_payload
    assert all(len(f"{c.args[0]}\r\n".encode()) <= 512 for c in client._send.call_args_list)


@pytest.mark.asyncio
async def test_privmsg_sends_short_message_as_single_line(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.SEND_DELAY = 0
    client._send = AsyncMock()

    await client.send_privmsg("#ai-chat", "درود")

    client._send.assert_awaited_once_with("PRIVMSG #ai-chat :درود")


# ---------------------------------------------------------------- تست‌های رگرسیون


@pytest.mark.asyncio
async def test_irc_joins_channel_only_after_welcome_001(sample_settings, memory_manager):
    # JOIN زودهنگام روی برخی شبکه‌ها بی‌صدا نادیده گرفته می‌شود؛
    # باید پس از تأیید ثبت‌نام (001) ارسال شود
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client._send = AsyncMock()

    await client._handle_line(":server 001 IRCAIBot :Welcome to the IRC Network")

    sent = [c.args[0] for c in client._send.call_args_list]
    assert f"JOIN {sample_settings.irc_channel}" in sent
    assert client._registered.is_set()


@pytest.mark.asyncio
async def test_irc_rotates_nick_on_433_and_uses_new_nick(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client._send = AsyncMock()
    nick = sample_settings.irc_nickname

    await client._handle_line(f":server 433 * {nick} :Nickname is already in use")

    assert client.nick == f"{nick}_1"
    sent = [c.args[0] for c in client._send.call_args_list]
    assert f"NICK {nick}_1" in sent

    # پیام‌های خودمان با نام جدید هم نباید پردازش شوند (جلوگیری از حلقه)
    client.send_privmsg = AsyncMock()
    await client._handle_line(f":{nick}_1!bot@host PRIVMSG #ai-chat :سلام")
    client.send_privmsg.assert_not_called()


@pytest.mark.asyncio
async def test_irc_nick_rotation_gives_up_after_max_attempts(
    sample_settings, memory_manager, monkeypatch
):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client._send = AsyncMock()
    sleeps = []

    async def fake_sleep(_):
        sleeps.append(1)

    monkeypatch.setattr("src.irc_client.asyncio.sleep", fake_sleep)

    for _ in range(client.NICK_ROTATION_ATTEMPTS + 2):
        await client._handle_line(":server 433 * nick :Nickname is already in use")

    # پس از سقف تلاش‌ها، نام دیگر تغییر نمی‌کند (تا تایم‌اوت ثبت‌نام، اتصال تازه می‌شود)
    assert client._nick_attempts > client.NICK_ROTATION_ATTEMPTS
    assert client.nick.startswith(sample_settings.irc_nickname)


@pytest.mark.asyncio
async def test_irc_registration_timeout_raises_connection_error(
    sample_settings, memory_manager, monkeypatch
):
    # سروری که هرگز 001 نمی‌فرستد نباید ربات را تا ابد کر و لال نگه دارد
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.REGISTER_TIMEOUT = 0.05
    reader, writer = FakeReader(), FakeWriter()
    monkeypatch.setattr(
        "src.irc_client.asyncio.open_connection",
        AsyncMock(return_value=(reader, writer)),
    )

    with pytest.raises(ConnectionError):
        await client._connect_once()


@pytest.mark.asyncio
async def test_irc_allowlist_blocks_unknown_nick(sample_settings, memory_manager):
    client = IRCClient(
        settings=sample_settings.model_copy(update={"irc_allowed_nicks": "Ali, Bob"}),
        memory=memory_manager,
    )
    client.send_privmsg = AsyncMock()
    nick = sample_settings.irc_nickname

    # «mallory» در فهرست سفید نیست، حتی اگر با حروف بزرگ/کوچک منشن کند
    await client._handle_line(f":mallory!user@host PRIVMSG #ai-chat :{nick} سلام")
    client.send_privmsg.assert_not_called()

    # «ALI» مجاز است (تطبیق بدون حساسیت به بزرگی حروف)
    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = ("درود!", None, {})
        await client._handle_line(f":ali!user@host PRIVMSG #ai-chat :{nick} سلام")
    mock_gen.assert_called_once()
    client.send_privmsg.assert_called_once()


@pytest.mark.asyncio
async def test_irc_llm_error_pops_dangling_user_message(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()
    nick = sample_settings.irc_nickname
    sender = "alice"

    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.side_effect = RuntimeError("مدل خراب است")
        await client._handle_line(f":{sender}!user@host PRIVMSG #ai-chat :{nick} سلام")

    # پرسش بی‌پاسخ نباید در حافظه بماند
    assert memory_manager.get_history(IRCClient._chat_id_for(sender)) == []
    assert "خطا در مدل" in client.send_privmsg.call_args[0][1]


@pytest.mark.asyncio
async def test_privmsg_preserves_code_indentation(sample_settings, memory_manager):
    # تورفتگی بلوک کد نباید حذف شود؛ فقط فاصلهٔ انتهای خط گرفته می‌شود
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.SEND_DELAY = 0
    client._send = AsyncMock()

    await client.send_privmsg("#ai-chat", "کد:\n    def f():\n        return 1   ")

    payloads = [_payload(c.args[0]) for c in client._send.call_args_list]
    assert payloads == ["کد:", "    def f():", "        return 1"]


@pytest.mark.asyncio
async def test_irc_joke_command_is_instant_and_free(sample_settings, memory_manager):
    from src.jokes import JOKES

    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()
    nick = sample_settings.irc_nickname

    # !joke نباید مدل را صدا بزند
    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        await client._handle_line(f":alice!user@host PRIVMSG #ai-chat :{nick} !joke")
        await client._handle_line(f":alice!user@host PRIVMSG #ai-chat :{nick} !joke")

    mock_gen.assert_not_called()
    replies = [c.args[1] for c in client.send_privmsg.call_args_list]
    assert len(replies) == 2
    assert all(any(j in r for j in JOKES) for r in replies)
    # دو جوک پیاپی نباید تکراری باشند
    assert replies[0] != replies[1]


@pytest.mark.asyncio
async def test_irc_tidies_messy_model_markdown(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()
    nick = sample_settings.irc_nickname

    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = ("پاسخ تمیز\n\n\n##", None, {})
        await client._handle_line(f":alice!user@host PRIVMSG #ai-chat :{nick} سلام")

    reply = client.send_privmsg.call_args[0][1]
    assert reply == "alice: پاسخ تمیز"
    assert "##" not in reply
    history = memory_manager.get_history(IRCClient._chat_id_for("alice"))
    assert history[-1].content == "پاسخ تمیز"


@pytest.mark.asyncio
async def test_irc_memory_commands_are_free_and_instant(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()
    nick = sample_settings.irc_nickname
    chat_id = IRCClient._chat_id_for("alice")

    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        await client._handle_line(
            f":alice!user@host PRIVMSG #ai-chat :{nick} !remember من قهوه‌خوارم"
        )
        await client._handle_line(f":alice!user@host PRIVMSG #ai-chat :{nick} !memories")
        await client._handle_line(f":alice!user@host PRIVMSG #ai-chat :{nick} !forget 1")

    # این دستورهای حافظه مدل را صدا نمی‌زنند
    mock_gen.assert_not_called()
    replies = [c.args[1] for c in client.send_privmsg.call_args_list]
    assert "قهوه‌خوارم" in replies[0]
    assert "1. من قهوه‌خوارم" in replies[1]
    assert "حذف شد" in replies[2]
    assert memory_manager.get_facts(chat_id) == []


@pytest.mark.asyncio
async def test_irc_mood_command_is_free_and_changes_mood(sample_settings, memory_manager):
    client = IRCClient(settings=sample_settings, memory=memory_manager)
    client.send_privmsg = AsyncMock()
    nick = sample_settings.irc_nickname
    chat_id = IRCClient._chat_id_for("bob")

    with patch("src.irc_client.chat_generate", new_callable=AsyncMock) as mock_gen:
        await client._handle_line(f":bob!user@host PRIVMSG #ai-chat :{nick} !mood")
        await client._handle_line(f":bob!user@host PRIVMSG #ai-chat :{nick} !mood poetic")
        await client._handle_line(f":bob!user@host PRIVMSG #ai-chat :{nick} !mood bogus")
        await client._handle_line(f":bob!user@host PRIVMSG #ai-chat :{nick} !mood none")

    # دستور مزاج مدل را صدا نمی‌زند
    mock_gen.assert_not_called()
    replies = [c.args[1] for c in client.send_privmsg.call_args_list]
    assert "مزاج‌ها" in replies[0]
    assert "شاعرانه" in replies[1]
    assert "وجود ندارد" in replies[2]
    assert memory_manager.get_mood(chat_id) == "none"


# ───────────────────────────── مسابقهٔ دانش (!quiz) ─────────────────────────────


def _irc_client(sample_settings, memory_manager):
    from src.irc_client import IRCClient

    return IRCClient(sample_settings, memory_manager)


def test_irc_quiz_starts_and_accepts_correct_option(sample_settings, memory_manager):
    client = _irc_client(sample_settings, memory_manager)

    start = client._handle_quiz_command("!quiz", "#room", "ali")
    assert start is not None and "پرسش ۱ از" in start and "1." in start

    round_ = client._quiz_channels["#room"]
    answer = client._handle_quiz_command(f"!quiz {round_.correct_index + 1}", "#room", "ali")
    assert "درست زد" in answer
    assert client.quiz.leaderboard(client._chat_id_for("#room"))[0]["score"] > 0
    assert "#room" not in client._quiz_channels


def test_irc_quiz_wrong_answer_keeps_round_open(sample_settings, memory_manager):
    client = _irc_client(sample_settings, memory_manager)
    client._handle_quiz_command("!quiz", "#room", "ali")
    round_ = client._quiz_channels["#room"]
    wrong = (round_.correct_index + 1) % 4

    reply = client._handle_quiz_command(f"!quiz {wrong + 1}", "#room", "ali")
    assert "اشتباه زد" in reply
    assert "#room" in client._quiz_channels


def test_irc_quiz_second_attempt_is_locked(sample_settings, memory_manager):
    client = _irc_client(sample_settings, memory_manager)
    client._handle_quiz_command("!quiz", "#room", "ali")
    round_ = client._quiz_channels["#room"]
    wrong = (round_.correct_index + 1) % 4

    client._handle_quiz_command(f"!quiz {wrong + 1}", "#room", "ali")
    locked = client._handle_quiz_command(f"!quiz {round_.correct_index + 1}", "#room", "ali")
    assert "جواب دادی" in locked


def test_irc_quiz_top_and_stop(sample_settings, memory_manager):
    client = _irc_client(sample_settings, memory_manager)
    assert "امتیازی ثبت نشده" in client._handle_quiz_command("!quiz top", "#room", "ali")

    client._handle_quiz_command("!quiz", "#room", "ali")
    assert "تمام شد" in client._handle_quiz_command("!quiz stop", "#room", "ali")
    assert "#room" not in client._quiz_channels


def test_irc_quiz_unknown_category_lists_options(sample_settings, memory_manager):
    client = _irc_client(sample_settings, memory_manager)
    reply = client._handle_quiz_command("!quiz xyz", "#room", "ali")
    assert "دستهٔ ناشناخته" in reply
    assert "science" in reply


def test_irc_quiz_ignores_non_quiz_commands(sample_settings, memory_manager):
    client = _irc_client(sample_settings, memory_manager)
    assert client._handle_quiz_command("!joke", "#room", "ali") is None
    assert client._handle_quiz_command("سلام", "#room", "ali") is None
