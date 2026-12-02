from src.jokes import JOKES, pick_joke


def test_joke_bank_is_well_formed():
    assert len(JOKES) >= 10, "بانک جوک باید حداقل ده جوک داشته باشد"
    assert all(isinstance(j, str) and j.strip() for j in JOKES)
    assert len(set(JOKES)) == len(JOKES), "جوک تکراری در بانک مجاز نیست"


def test_pick_joke_returns_member_of_bank():
    for _ in range(20):
        assert pick_joke() in JOKES


def test_pick_joke_avoids_immediate_repeat():
    last = None
    for _ in range(30):
        joke = pick_joke(last)
        assert joke in JOKES
        assert joke != last, "جوک پشت‌سرهم نباید تکرار شود"
        last = joke


def test_pick_joke_falls_back_when_bank_is_single_joke(monkeypatch):
    import src.jokes as jokes_module

    monkeypatch.setattr(jokes_module, "JOKES", ("تنها جوک!",))
    # حتی وقتی تنها جوک هم exclude شود، باید برگردد نه اینکه کرش کند
    assert jokes_module.pick_joke("تنها جوک!") == "تنها جوک!"
