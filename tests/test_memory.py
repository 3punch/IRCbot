from src.memory import MemoryManager


def test_memory_add_and_retrieve(memory_manager):
    chat_id = 12345
    memory_manager.add_user_message(chat_id, "سلام، چطوری؟")
    memory_manager.add_assistant_message(chat_id, "سلام! من عالی هستم، چه کمکی از دستم برمی‌آید؟")

    messages = memory_manager.get_messages_for_llm(chat_id)
    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "سلام، چطوری؟"
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "سلام! من عالی هستم، چه کمکی از دستم برمی‌آید؟"


def test_memory_pruning(memory_manager):
    chat_id = 9999
    # max_turns is 5, meaning max 10 messages kept
    for i in range(12):
        memory_manager.add_user_message(chat_id, f"پرسش شماره {i}")
        memory_manager.add_assistant_message(chat_id, f"پاسخ شماره {i}")

    session = memory_manager.get_or_create_session(chat_id)
    assert len(session.messages) == 10
    assert session.messages[-1].content == "پاسخ شماره 11"
    assert session.messages[0].content == "پرسش شماره 7"


def test_memory_clear(memory_manager):
    chat_id = 5555
    memory_manager.add_user_message(chat_id, "پیام تست")
    memory_manager.clear(chat_id)

    messages = memory_manager.get_messages_for_llm(chat_id)
    # Only system message remains
    assert len(messages) == 1
    assert messages[0]["role"] == "system"


def test_memory_persona_and_custom_prompt(memory_manager):
    chat_id = 7777
    memory_manager.set_persona(chat_id, "coder")
    session = memory_manager.get_or_create_session(chat_id)
    assert session.persona_id == "coder"

    messages = memory_manager.get_messages_for_llm(chat_id)
    assert "مهندس" in messages[0]["content"] or "نرم‌افزار" in messages[0]["content"]

    # Setting custom prompt overrides persona system prompt
    memory_manager.set_custom_prompt(chat_id, "شما یک دستیار متخصص در لینوکس هستید.")
    messages = memory_manager.get_messages_for_llm(chat_id)
    assert messages[0]["content"] == "شما یک دستیار متخصص در لینوکس هستید."


def test_memory_model_override(memory_manager):
    chat_id = 8888
    assert memory_manager.get_model(chat_id, "default-model") == "default-model"

    memory_manager.set_model(chat_id, "deepseek-r1:14b")
    assert memory_manager.get_model(chat_id, "default-model") == "deepseek-r1:14b"

    memory_manager.set_model(chat_id, None)
    assert memory_manager.get_model(chat_id, "default-model") == "default-model"


def test_memory_persistence(temp_state_dir):
    manager1 = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    chat_id = 4321
    manager1.add_user_message(chat_id, "یادت باشه عدد شانس من ۷ است")
    manager1.add_assistant_message(chat_id, "یادم ماند، ۷.")
    manager1.set_persona(chat_id, "creative")

    # Reload in a new manager instance
    manager2 = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    session = manager2.get_or_create_session(chat_id)
    assert session.persona_id == "creative"
    assert len(session.messages) == 2
    assert session.messages[0].content == "یادت باشه عدد شانس من ۷ است"


def test_memory_stats(memory_manager):
    chat_id = 1111
    stats_empty = memory_manager.get_stats(chat_id)
    assert stats_empty["turns"] == 0

    memory_manager.add_user_message(chat_id, "سلام")
    memory_manager.add_assistant_message(chat_id, "درود")
    memory_manager.add_user_message(chat_id, "خوبی؟")

    stats = memory_manager.get_stats(chat_id)
    assert stats["turns"] == 2
    assert stats["messages_count"] == 3


def test_memory_load_survives_corrupt_entry(temp_state_dir):
    import json
    import os

    os.makedirs(temp_state_dir, exist_ok=True)
    file_path = os.path.join(temp_state_dir, "chat_memory.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "not-a-number": {"messages": []},
                "1234": {"persona_id": "coder", "messages": [{"role": "user", "content": "hi"}]},
            },
            f,
        )

    manager = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    # جلسه سالم باید بازیابی شود و جلسه خراب نباید کل فایل را از بین ببرد
    assert manager.get_or_create_session(1234).persona_id == "coder"
    assert len(manager.get_or_create_session(1234).messages) == 1


def test_get_history_returns_copy(memory_manager):
    memory_manager.add_user_message(1, "سلام")
    history = memory_manager.get_history(1)
    assert [m.content for m in history] == ["سلام"]
    # دست‌کاری خروجی نباید حافظه اصلی را تغییر دهد
    history.clear()
    assert len(memory_manager.get_history(1)) == 1


def test_remove_last_turn_drops_user_and_assistant(memory_manager):
    memory_manager.add_user_message(1, "پرسش")
    memory_manager.add_assistant_message(1, "پاسخ")

    assert memory_manager.remove_last_turn(1) == 2
    assert memory_manager.get_stats(1)["messages_count"] == 0
    # روی حافظه خالی نباید خطا بدهد
    assert memory_manager.remove_last_turn(1) == 0


def test_pop_last_user_message_removes_only_dangling_user(memory_manager):
    memory_manager.add_user_message(1, "پرسش بی‌پاسخ")
    assert memory_manager.pop_last_user_message(1) is True
    assert memory_manager.get_stats(1)["messages_count"] == 0
    # پیام دوم باید حذف نشود؛ آخرین پیام کاربر نیست
    memory_manager.add_user_message(1, "پرسش")
    memory_manager.add_assistant_message(1, "پاسخ")
    assert memory_manager.pop_last_user_message(1) is False
    assert memory_manager.get_stats(1)["messages_count"] == 2
    # روی چت ناشناخته هم نباید خطا بدهد
    assert memory_manager.pop_last_user_message(999) is False


def test_sessions_beyond_max_saved_are_evicted(temp_state_dir):
    import json

    # ابتدا بدون سقف، سپس با فعال‌کردن سقف و زمان‌های متمایز برای قطعیت تست
    manager = MemoryManager(state_dir=temp_state_dir, max_turns=5, max_saved_sessions=0)
    for i in range(6):
        manager.add_user_message(1000 + i, f"پیام {i}")
        manager._sessions[1000 + i].updated_at = f"2026-01-{10 + i:02d}T00:00:00+00:00"

    manager.max_saved_sessions = 3
    manager._save()

    # سه نشست آخر باید بمانند و قدیمی‌ترین‌ها حذف شوند
    assert set(manager._sessions) == {1003, 1004, 1005}
    with open(manager.file_path, encoding="utf-8") as f:
        saved = json.load(f)
    assert len(saved) == 3


def test_default_persona_applies_to_new_sessions(temp_state_dir):
    # پیش از رفع باگ، تنظیم DEFAULT_PERSONA هرگز به نشست‌ها منتقل نمی‌شد
    manager = MemoryManager(state_dir=temp_state_dir, max_turns=5, default_persona="coder")
    session = manager.get_or_create_session(4242)
    assert session.persona_id == "coder"

    messages = manager.get_messages_for_llm(4242)
    assert "مهندس" in messages[0]["content"] or "نرم‌افزار" in messages[0]["content"]

    # نامعتبر بودن شخصیت باید به general برگردد، نه کرش
    fallback = MemoryManager(
        state_dir=temp_state_dir, max_turns=5, default_persona="no-such-persona"
    )
    assert fallback.default_persona == "general"


# ============================================================ حافظهٔ ماندگار (real facts)
def test_add_fact_and_get_facts(memory_manager):
    chat_id = 4242
    assert memory_manager.add_fact(chat_id, "من پایتونی‌ام") == "added"
    assert memory_manager.add_fact(chat_id, "تهران را دوست دارم") == "added"
    assert memory_manager.get_facts(chat_id) == ["من پایتونی‌ام", "تهران را دوست دارم"]


def test_add_duplicate_fact_is_rejected(memory_manager):
    chat_id = 4243
    memory_manager.add_fact(chat_id, "زبانم فارسی است")
    assert memory_manager.add_fact(chat_id, "زبانم فارسی است") == "duplicate"
    assert memory_manager.get_facts(chat_id) == ["زبانم فارسی است"]


def test_add_fact_respects_max(memory_manager):
    chat_id = 4244
    for i in range(20):
        assert memory_manager.add_fact(chat_id, f"واقعیت {i}") == "added"
    assert memory_manager.add_fact(chat_id, "واقعیت ۲۱") == "full"


def test_forget_fact_by_number(memory_manager):
    chat_id = 4245
    memory_manager.add_fact(chat_id, "اولی")
    memory_manager.add_fact(chat_id, "دومی")
    removed = memory_manager.forget_fact(chat_id, "1")
    assert removed == "اولی"
    assert memory_manager.get_facts(chat_id) == ["دومی"]


def test_forget_fact_by_exact_text_and_missing(memory_manager):
    chat_id = 4246
    memory_manager.add_fact(chat_id, "متن دقیق")
    assert memory_manager.forget_fact(chat_id, "متن دقیق") == "متن دقیق"
    assert memory_manager.get_facts(chat_id) == []
    assert memory_manager.forget_fact(chat_id, "۹۹") is None


def test_facts_are_injected_into_llm_system_prompt(memory_manager):
    chat_id = 4247
    memory_manager.add_user_message(chat_id, "سلام")
    memory_manager.add_fact(chat_id, "کاربرگیاه‌خوار است")
    messages = memory_manager.get_messages_for_llm(chat_id)
    system_text = messages[0]["content"]
    assert "گیاه‌خوار است" in system_text


def test_facts_persist_across_reload(temp_state_dir):
    # add_fact خودش روی دیسک ذخیره می‌کند؛ بارگذاری مجدد باید آن را برگرداند
    manager_a = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    manager_a.add_fact(777, "واقعیتِ ماندگار")

    manager_b = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    assert manager_b.get_facts(777) == ["واقعیتِ ماندگار"]


def test_facts_survive_session_clear(memory_manager):
    # /new حافظهٔ گفتگو را پاک می‌کند اما واقعیت‌های ماندگار باید بمانند
    chat_id = 4248
    memory_manager.add_user_message(chat_id, "سلام")
    memory_manager.add_fact(chat_id, "ماندگار")
    memory_manager.clear(chat_id)
    assert memory_manager.get_facts(chat_id) == ["ماندگار"]
    assert memory_manager.get_stats(chat_id)["turns"] == 0


# ============================================================ مزاج و خلاصه (Mood & Summary)
def test_mood_defaults_to_none_and_is_settable(memory_manager):
    chat_id = 6100
    assert memory_manager.get_mood(chat_id) == "none"
    resolved = memory_manager.set_mood(chat_id, "poetic")
    assert resolved == "poetic"
    assert memory_manager.get_mood(chat_id) == "poetic"


def test_set_mood_invalid_falls_back_to_none(memory_manager):
    chat_id = 6101
    assert memory_manager.set_mood(chat_id, "چاپلوس") == "none"
    assert memory_manager.get_mood(chat_id) == "none"


def test_mood_injected_into_system_prompt(memory_manager):
    chat_id = 6102
    memory_manager.set_mood(chat_id, "storyteller")
    memory_manager.add_user_message(chat_id, "سلام")
    system_text = memory_manager.get_messages_for_llm(chat_id)[0]["content"]
    assert "قصه" in system_text


def test_mood_persists_across_reload(temp_state_dir):
    manager_a = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    manager_a.set_mood(888, "noir")

    manager_b = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    assert manager_b.get_mood(888) == "noir"


def test_summary_set_get_and_prompt_injection(memory_manager):
    chat_id = 6103
    assert memory_manager.get_summary(chat_id) == ""
    memory_manager.set_summary(chat_id, "کاربر درباره پروژه‌اش پرسید.")
    memory_manager.add_user_message(chat_id, "بعدش؟")
    system_text = memory_manager.get_messages_for_llm(chat_id)[0]["content"]
    assert "خلاصهٔ گفتگوهای گذشته" in system_text
    assert "پروژه‌اش" in system_text


def test_get_condensable_messages_removes_old_keeps_recent(memory_manager):
    chat_id = 6104
    for i in range(10):
        memory_manager.add_user_message(chat_id, f"پیام {i}")
    condensable = memory_manager.get_condensable_messages(chat_id, keep_recent=4)
    assert len(condensable) == 6
    assert condensable[0].content == "پیام 0"
    # پیام‌های قدیمی حذف شده و ۴ آخر مانده‌اند
    remaining = memory_manager.get_history(chat_id)
    assert len(remaining) == 4
    assert remaining[-1].content == "پیام 9"


def test_get_condensable_below_keep_recent_is_noop(memory_manager):
    chat_id = 6105
    memory_manager.add_user_message(chat_id, "یکی")
    assert memory_manager.get_condensable_messages(chat_id, keep_recent=4) == []
    assert len(memory_manager.get_history(chat_id)) == 1


def test_clear_keeps_mood_and_summary(memory_manager):
    chat_id = 6106
    memory_manager.set_mood(chat_id, "energetic")
    memory_manager.set_summary(chat_id, "خلاصه")
    memory_manager.add_user_message(chat_id, "سلام")
    memory_manager.clear(chat_id)
    assert memory_manager.get_mood(chat_id) == "energetic"
    assert memory_manager.get_summary(chat_id) == "خلاصه"


def test_corrupted_loaded_session_is_sanitized(temp_state_dir):
    import json
    from pathlib import Path

    from src.memory import MAX_FACTS_PER_SESSION, MemoryManager

    path = Path(temp_state_dir) / "chat_memory.json"
    payload = {
        "55": "not-a-dict",
        "77": {
            "persona_id": "does-not-exist",
            "mood_id": "nope",
            "custom_system_prompt": 123,
            "model_override": ["bad"],
            "facts": ["a", "a", "  ", 5] + [f"f{i}" for i in range(30)],
            "summary": 99,
            "messages": [
                {"role": "system", "content": "injected"},
                {"role": "user", "content": "سلام"},
                {"role": "assistant", "content": 42},
                "bad",
            ]
            + [{"role": "user", "content": f"m{i}"} for i in range(20)],
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    manager = MemoryManager(state_dir=temp_state_dir, max_turns=3)

    assert manager.get_history(55) == []
    stats = manager.get_stats(77)
    assert stats["persona_id"] == "general"
    assert manager.get_mood(77) == "none"
    assert manager.get_summary(77) == ""
    facts = manager.get_facts(77)
    assert facts[0] == "a"
    assert len(facts) == MAX_FACTS_PER_SESSION
    history = manager.get_history(77)
    assert {m.role for m in history} <= {"user", "assistant"}
    assert len(history) <= 6
    assert manager.get_or_create_session(77).custom_system_prompt is None


def test_state_file_is_private(temp_state_dir):
    import os
    import stat

    from src.memory import MemoryManager

    manager = MemoryManager(state_dir=temp_state_dir, max_turns=5)
    manager.add_user_message(1, "سلام")
    assert stat.S_IMODE(os.stat(manager.file_path).st_mode) & 0o077 == 0
    assert stat.S_IMODE(os.stat(temp_state_dir).st_mode) & 0o077 == 0
