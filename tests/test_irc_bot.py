import pytest

import irc_bot


@pytest.mark.asyncio
async def test_main_async_returns_early_when_irc_disabled(monkeypatch, sample_settings):
    settings = sample_settings.model_copy(update={"irc_enabled": False})
    monkeypatch.setattr(irc_bot, "get_settings", lambda: settings)

    created: list[object] = []

    class FakeClient:
        def __init__(self, settings, memory):
            created.append(settings)

        async def connect_and_run(self):
            raise AssertionError("با IRC_ENABLED=false نباید اجرا شود")

    monkeypatch.setattr(irc_bot, "IRCClient", FakeClient)

    await irc_bot.main_async()

    assert created == []


@pytest.mark.asyncio
async def test_main_async_runs_client_when_irc_enabled(monkeypatch, sample_settings):
    settings = sample_settings.model_copy(update={"irc_enabled": True})
    monkeypatch.setattr(irc_bot, "get_settings", lambda: settings)

    calls: list[str] = []

    class FakeClient:
        def __init__(self, settings, memory):
            calls.append("init")

        async def connect_and_run(self):
            calls.append("run")

    monkeypatch.setattr(irc_bot, "IRCClient", FakeClient)

    await irc_bot.main_async()

    assert calls == ["init", "run"]
