from unittest.mock import AsyncMock, patch

import pytest

from src.irc_client import IRCClient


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
