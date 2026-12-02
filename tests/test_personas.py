from src.personas import get_persona, list_personas


def test_personas_exist():
    personas = list_personas()
    assert len(personas) >= 5
    ids = [p.id for p in personas]
    assert "general" in ids
    assert "joker" in ids
    assert "coder" in ids
    assert "creative" in ids
    assert "academic" in ids
    assert "concise" in ids


def test_funny_personas_exist():
    ids = [p.id for p in list_personas()]
    for fun_id in ("pirate", "gamer", "hype"):
        assert fun_id in ids
    # ids must stay unique and all fields non-empty
    personas = list_personas()
    assert len({p.id for p in personas}) == len(personas)
    for p in personas:
        assert p.name.strip() and p.icon and p.description.strip()
        assert len(p.system_prompt) > 50


def test_get_persona_valid():
    coder = get_persona("coder")
    assert coder.id == "coder"
    assert "نرم‌افزار" in coder.name or "کد" in coder.name
    assert len(coder.system_prompt) > 20


def test_get_persona_fallback_to_general():
    unknown = get_persona("unknown_persona_xyz")
    assert unknown.id == "general"


def test_general_persona_enforces_format_proportionality():
    # پاسخ‌های محاوره‌ای باید بدون عنوان و طبقه‌بندی اضافی باشند
    prompt = get_persona("general").system_prompt
    assert "عناوین" in prompt
    assert "محاوره‌ای" in prompt
    assert "بدون عنوان" in prompt
