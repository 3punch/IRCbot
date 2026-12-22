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


# ============================================================ مزاج در وب
def test_moods_endpoints(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    data = client.get("/api/moods").json()
    assert data["current"]["id"] == "none"
    assert len(data["available"]) >= 5

    ok = client.post("/api/mood", json={"mood_id": "poetic"})
    assert ok.status_code == 200
    assert memory_manager.get_mood(WEB_CHAT_ID) == "poetic"

    rnd = client.post("/api/mood", json={"mood_id": "random"})
    assert rnd.status_code == 200
    assert rnd.json()["id"] != "none"

    bad = client.post("/api/mood", json={"mood_id": "namresh"})
    assert bad.status_code == 400


# ============================================================ پایگاه دانش در وب
def test_knowledge_endpoints(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    assert client.get("/api/knowledge").json()["chunks"] == 0

    added = client.post(
        "/api/knowledge", json={"text": "داکر کانتینرها را مدیریت می‌کند.", "source": "داکر"}
    )
    assert added.status_code == 200
    assert added.json()["added"] >= 1

    search = client.post("/api/knowledge/search", json={"query": "کانتینر داکر"})
    results = search.json()["results"]
    assert results and results[0]["source"] == "داکر"

    # httpx مستقیماً بدنه به DELETE نمی‌دهد؛ از request عمومی استفاده می‌کنیم
    cleared = client.request("DELETE", "/api/knowledge", json={"source": "داکر"})
    assert cleared.status_code == 200
    assert cleared.json()["chunks"] == 0


def test_knowledge_rejects_empty_inputs(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    assert client.post("/api/knowledge", json={"text": "  "}).status_code == 400
    assert client.post("/api/knowledge/search", json={"query": ""}).status_code == 400


def test_chat_uses_rag_context_when_kb_populated(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    client.post("/api/knowledge", json={"text": "پایتون برای علم داده عالی است.", "source": "داده"})

    captured: dict = {}

    async def fake_stream(**kwargs):
        captured.update(kwargs)
        yield "پاسخ"

    with patch("src.webapp.stream_generate", fake_stream):
        response = client.post("/api/chat", json={"message": "علم داده با چی خوبه؟"})

    assert response.status_code == 200
    messages = captured["messages"]
    assert messages[1]["role"] == "system"
    assert "علم داده" in messages[1]["content"]
    # تاریخچه باید پرسش خام را نگه دارد نه زمینهٔ الصاقی
    history = memory_manager.get_history(WEB_CHAT_ID)
    assert history[0].content == "علم داده با چی خوبه؟"


# ============================================================ صدا در وب
def test_tts_endpoint_returns_424_when_local_audio_unavailable(sample_settings, memory_manager):
    from src.audio import AudioError

    client = _client(sample_settings, memory_manager)
    with patch(
        "src.webapp.synthesize_speech",
        AsyncMock(side_effect=AudioError("ساخت گفتار ناموفق بود.")),
    ):
        response = client.post("/api/tts", json={"text": "سلام"})
    assert response.status_code == 424


def test_tts_endpoint_returns_audio(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    with patch("src.webapp.synthesize_speech", AsyncMock(return_value=b"OGG")):
        response = client.post("/api/tts", json={"text": "سلام"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/ogg"
    assert response.content == b"OGG"


def test_stt_endpoint_rejects_empty_body(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    response = client.post("/api/stt", content=b"")
    assert response.status_code == 400


def test_stt_endpoint_returns_text(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    with patch("src.webapp.transcribe_audio", AsyncMock(return_value="سلام از میکروفون")):
        response = client.post("/api/stt?filename=voice.webm", content=b"webm-bytes")
    assert response.status_code == 200
    assert response.json()["text"] == "سلام از میکروفون"


# ============================================================ خلاصه‌سازی خودکار در وب
def test_web_chat_triggers_auto_summarize(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    async def fake_stream(**kwargs):
        yield "پاسخ"

    with (
        patch("src.webapp.stream_generate", fake_stream),
        patch("src.webapp.summarize_conversation", AsyncMock(return_value=None)) as mock_sum,
    ):
        response = client.post("/api/chat", json={"message": "سلام"})

    assert response.status_code == 200
    mock_sum.assert_awaited_once()


def test_web_auto_summarize_llm_timeout_is_not_capped(sample_settings, memory_manager):
    """خلاصه‌سازی وب هم سقف ۲۰ ثانیه‌ای ندارد؛ همان LLM_TIMEOUT را می‌دهد."""
    client = _client(sample_settings, memory_manager, llm_timeout=0)
    captured: dict = {}

    async def fake_stream(**kwargs):
        yield "پاسخ"

    async def fake_summary(*args, **kwargs):
        await kwargs["llm_summarize"]("کاربر: سلام")
        return None

    async def fake_llm(transcript, **kwargs):
        captured.update(kwargs)
        return "خلاصه"

    with (
        patch("src.webapp.stream_generate", fake_stream),
        patch("src.webapp.summarize_conversation", side_effect=fake_summary),
        patch("src.webapp.llm_summarize_with", fake_llm),
    ):
        response = client.post("/api/chat", json={"message": "سلام"})

    assert response.status_code == 200
    assert captured["timeout"] == 0


def test_quiz_api_exposes_categories_and_leaderboard(sample_settings, memory_manager):
    """داشبورد باید دسته‌ها، تعداد پرسش و جدول امتیاز را نشان دهد."""
    client = _client(sample_settings, memory_manager)
    res = client.get("/api/quiz")
    assert res.status_code == 200
    data = res.json()
    assert data["total_questions"] >= 40
    ids = {c["id"] for c in data["categories"]}
    assert {"science", "history", "geography", "literature", "technology"} <= ids
    assert all(c["count"] >= 8 for c in data["categories"])
    assert isinstance(data["leaderboard"], list)
    assert data["round_seconds"] > 0


def test_quiz_api_reset_clears_scores(sample_settings, memory_manager):
    """ریست جدول امتیاز از داشبورد باید فایل ماندگار را هم پاک کند."""
    from src.quiz import QuizEngine

    writer = QuizEngine(state_dir=sample_settings.state_dir)
    round_ = writer.start_match(WEB_CHAT_ID)
    writer.answer(WEB_CHAT_ID, 42, "بازیکن وب", round_.correct_index)

    client = _client(sample_settings, memory_manager)
    before = client.get("/api/quiz").json()["leaderboard"]
    assert before and before[0]["name"] == "بازیکن وب"

    res = client.post("/api/quiz/reset")
    assert res.status_code == 200
    assert res.json()["removed"] == 1
    assert client.get("/api/quiz").json()["leaderboard"] == []


# ============================================================ امنیت، اعتبارسنجی و سلامت
def test_health_endpoint_needs_no_token(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager, web_token="secret")
    res = client.get("/healthz")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_security_headers_and_no_store(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert "script-src 'self'" in res.headers["content-security-policy"]
    api = client.get("/api/personas")
    assert api.headers["cache-control"] == "no-store"


def test_dashboard_assets_are_served_separately(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    html = client.get("/").text
    assert "/static/app.js" in html
    assert "/static/styles.css" in html
    # هیچ هندلر inline در HTML نباید باشد تا CSP سخت‌گیرانه کار کند
    assert "onclick=" not in html
    js = client.get("/static/app.js")
    css = client.get("/static/styles.css")
    assert js.status_code == 200 and "sendMessage" in js.text
    assert css.status_code == 200 and ".sidebar-open" in css.text
    assert client.get("/static/favicon.svg").status_code == 200
    assert client.get("/favicon.ico").status_code == 200


def test_token_is_not_accepted_from_query_string(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager, web_token="secret")
    assert client.get("/api/status?token=secret").status_code == 401
    assert client.get("/api/status", headers={"X-Web-Token": "secret"}).status_code == 200


def test_invalid_json_bodies_return_400(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)
    bad = client.post("/api/persona", content=b"{bad", headers={"Content-Type": "application/json"})
    assert bad.status_code == 400
    not_object = client.post("/api/facts", json=["not", "an", "object"])
    assert not_object.status_code == 400


def test_tts_rejects_empty_and_oversize_text(sample_settings, memory_manager):
    from src.webapp import MAX_TTS_CHARS

    client = _client(sample_settings, memory_manager)
    assert client.post("/api/tts", json={"text": ""}).status_code == 400
    oversize = client.post("/api/tts", json={"text": "ا" * (MAX_TTS_CHARS + 1)})
    assert oversize.status_code == 400


def test_request_size_limits_return_413(sample_settings, memory_manager, monkeypatch):
    import src.webapp as webapp_module

    monkeypatch.setattr(webapp_module, "MAX_STT_BYTES", 8)
    client = _client(sample_settings, memory_manager)
    assert client.post("/api/stt", content=b"x" * 9).status_code == 413
    huge = client.post(
        "/api/stt",
        content=b"x",
        headers={"Content-Length": str(webapp_module.MAX_REQUEST_BYTES + 1)},
    )
    assert huge.status_code == 413


def test_field_validation_limits(sample_settings, memory_manager):
    from src.webapp import MAX_FACT_CHARS, MAX_KNOWLEDGE_TEXT_CHARS

    client = _client(sample_settings, memory_manager)
    assert client.post("/api/facts", json={"fact": "x" * (MAX_FACT_CHARS + 1)}).status_code == 400
    assert client.post("/api/facts", json={"fact": 123}).status_code == 400
    assert client.post("/api/knowledge/search", json={"query": "x", "k": 0}).status_code == 400
    assert client.post("/api/knowledge/search", json={"query": "x", "k": "abc"}).status_code == 400
    big_text = "م" * (MAX_KNOWLEDGE_TEXT_CHARS + 1)
    assert client.post("/api/knowledge", json={"text": big_text}).status_code == 400


def test_stream_error_hides_internal_exception_details(sample_settings, memory_manager):
    client = _client(sample_settings, memory_manager)

    async def broken_stream(**kwargs):
        yield "بخش اول "
        raise RuntimeError("secret-internal-path /etc/passwd")

    with patch("src.webapp.stream_generate", broken_stream):
        response = client.post("/api/chat", json={"message": "سلام"})

    events = _sse_events(response.text)
    error_events = [e for e in events if e["type"] == "error"]
    assert error_events
    assert "secret-internal-path" not in error_events[0]["text"]
    assert "دوباره تلاش" in error_events[0]["text"]
