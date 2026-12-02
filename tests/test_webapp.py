"""تست‌های داشبورد وب (FastAPI TestClient)."""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from src.webapp import WEB_CHAT_ID, _demo_response, _tokens_per_sec, create_app


def _client(sample_settings, memory_manager, **settings_update):
    settings = sample_settings
    if settings_update:
        settings = sample_settings.model_copy(update=settings_update)
    return TestClient(create_app(settings, memory_manager))


def _sse_events(text: str) -> list[dict]:
    """استخراج رویدادهای data: از خروجی خام SSE."""
    import json

    events = []
    for block in text.split("\n\n"):
        block = block.strip()
        if block.startswith("data:"):
            events.append(json.loads(block[len("data:") :].strip()))
    return events


def test_index_serves_dashboard(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    response = client.get("/")
    assert response.status_code == 200
    assert "IRCbot" in response.text
    assert "persona-grid" in response.text


def test_status_reports_model_and_demo_mode(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    with patch("src.webapp._probe_ollama", AsyncMock(return_value=False)):
        response = client.get("/api/status")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == sample_settings.model_name
    assert body["ollama_ok"] is False
    assert body["demo_mode"] is True
    assert body["persona"]["id"] == "general"


def test_chat_streams_real_model_answer(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    async def fake_stream(**kwargs):
        meta = kwargs.get("meta")
        if isinstance(meta, dict):
            meta["eval_count"] = 10
            meta["eval_duration"] = 1_000_000_000
        yield "سلام "
        yield "دنیا!"

    with patch("src.webapp.stream_generate", fake_stream):
        response = client.post("/api/chat", json={"message": "سلام"})

    assert response.status_code == 200
    events = _sse_events(response.text)
    types = [e["type"] for e in events]
    assert types == ["delta", "delta", "done"]
    assert events[0]["text"] == "سلام "
    done = events[-1]
    assert done["demo"] is False
    assert done["tokens_per_sec"] == 10.0

    # پرسش و پاسخ باید در حافظهٔ چت وب ثبت شده باشند
    history = memory_manager.get_history(WEB_CHAT_ID)
    assert [m.role for m in history] == ["user", "assistant"]
    assert history[-1].content == "سلام دنیا!"


def test_chat_falls_back_to_demo_when_model_down(sample_settings, memory_manager, monkeypatch):
    monkeypatch.setattr("src.webapp.DEMO_CHUNK_DELAY", 0.0)
    client = _client(sample_settings, memory_manager)

    with patch("src.webapp.stream_generate", side_effect=ConnectionError("no ollama")):
        response = client.post("/api/chat", json={"message": "سلام"})

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert events[-1]["type"] == "done"
    assert events[-1]["demo"] is True
    full_text = "".join(e["text"] for e in events if e["type"] == "delta")
    assert "IRCbot" in full_text

    # پاسخ نمایشی هم باید در حافظه بماند تا گفتگو پیوسته باشد
    history = memory_manager.get_history(WEB_CHAT_ID)
    assert len(history) == 2
    assert history[0].content == "سلام"


def test_chat_rejects_empty_and_oversize_messages(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    assert client.post("/api/chat", json={"message": "  "}).status_code == 400
    assert client.post("/api/chat", json={"message": "ا" * 8001}).status_code == 400
    # پیام رد شده نباید در حافظه بماند
    assert memory_manager.get_history(WEB_CHAT_ID) == []


def test_facts_crud(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    added = client.post("/api/facts", json={"fact": "اسم من سارا است"})
    assert added.status_code == 200
    assert added.json()["status"] == "added"

    duplicate = client.post("/api/facts", json={"fact": "اسم من سارا است"})
    assert duplicate.json()["status"] == "duplicate"

    sessions = client.get("/api/sessions").json()
    web = next(s for s in sessions if s["chat_id"] == WEB_CHAT_ID)
    assert web["facts"] == ["اسم من سارا است"]

    deleted = client.delete("/api/facts/1")
    assert deleted.status_code == 200
    assert deleted.json()["removed"] == "اسم من سارا است"
    assert client.get("/api/sessions").json()[0]["facts"] == []

    assert client.delete("/api/facts/9").status_code == 404


def test_clear_keeps_persistent_facts(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    client.post("/api/facts", json={"fact": "ماندگار"})
    memory_manager.add_user_message(WEB_CHAT_ID, "سلام")

    cleared = client.post("/api/clear")
    assert cleared.status_code == 200
    assert cleared.json()["facts_kept"] == ["ماندگار"]
    assert memory_manager.get_history(WEB_CHAT_ID) == []


def test_persona_switch_and_validation(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    ok = client.post("/api/persona", json={"persona_id": "joker"})
    assert ok.status_code == 200
    assert memory_manager.get_or_create_session(WEB_CHAT_ID).persona_id == "joker"

    bad = client.post("/api/persona", json={"persona_id": "nonexistent"})
    assert bad.status_code == 400


def test_history_and_export(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    memory_manager.add_user_message(WEB_CHAT_ID, "سلام")
    memory_manager.add_assistant_message(WEB_CHAT_ID, "درود!")

    history = client.get("/api/history").json()
    assert [m["role"] for m in history] == ["user", "assistant"]

    exported = client.get("/api/export")
    assert exported.status_code == 200
    assert "attachment" in exported.headers["content-disposition"]
    assert "درود!" in exported.text


def test_token_auth_protects_api(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager, web_token="secret")

    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", headers={"X-Web-Token": "secret"}).status_code == 200
    # صفحهٔ اصلی همیشه باز است تا فرم توکن نمایش داده شود
    assert client.get("/").status_code == 200


def test_tokens_per_sec_variants():
    assert _tokens_per_sec({"eval_count": 100, "eval_duration": 2_000_000_000}, 99) == 50.0
    assert _tokens_per_sec({"eval_count": 40}, 4.0) == 10.0
    assert _tokens_per_sec({}, 1.0) == 0.0
    assert _tokens_per_sec({"eval_count": 0}, 1.0) == 0.0


def test_demo_response_keyword_selection():
    assert "IRCbot" in _demo_response("سلام!")
    assert "```python" in _demo_response("یه کد پایتون بنویس")
    assert "حالت نمایشی" in _demo_response("هوا چطوره؟")
