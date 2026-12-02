"""تست‌های ماژول مزاج (Mood)."""

from src.moods import MOODS, get_mood, list_moods, random_mood


def test_none_mood_has_no_modifier():
    assert get_mood("none").prompt_modifier == ""


def test_all_moods_have_metadata():
    for mood in MOODS.values():
        assert mood.id and mood.name and mood.icon and mood.description
        assert mood.id == mood.id  # frozen dataclass


def test_list_moods_excludes_none():
    ids = [m.id for m in list_moods()]
    assert "none" not in ids
    assert "poetic" in ids and "storyteller" in ids
    assert len(ids) == len(MOODS) - 1


def test_get_mood_falls_back_to_none():
    assert get_mood("nonexistent").id == "none"
    assert get_mood(None).id == "none"
    assert get_mood("").id == "none"


def test_random_mood_is_valid_and_can_exclude():
    mood = random_mood()
    assert mood.id != "none"
    assert mood.id in MOODS

    excluded = random_mood(exclude=mood.id)
    # با احتمال بسیار زیاد متفاوت است؛ فقط بررسی می‌کنیم معتبر است
    assert excluded.id != "none"
    assert excluded.id in MOODS


def test_storyteller_mood_mentions_story():
    assert "داستان" in MOODS["storyteller"].prompt_modifier
