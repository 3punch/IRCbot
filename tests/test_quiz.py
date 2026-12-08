"""تست‌های موتور مسابقهٔ دانش — بانک پرسش، امتیازدهی، تایمر و ماندگاری."""

import json
import random

import pytest

from src.quiz import (
    QUIZ_CATEGORIES,
    QUIZ_QUESTIONS,
    QuizEngine,
    QuizQuestion,
    normalize_category,
)


class FakeClock:
    """ساعت قابل‌کنترل تا تست‌ها به گذر زمان واقعی وابسته نباشند."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_engine(tmp_path, **kwargs) -> QuizEngine:
    defaults = {
        "state_dir": str(tmp_path),
        "round_seconds": 30,
        "questions_per_match": 5,
        "rng": random.Random(7),
        "clock": FakeClock(),
    }
    defaults.update(kwargs)
    return QuizEngine(**defaults)


# ───────────────────────────── بانک پرسش ─────────────────────────────


def test_bank_has_enough_questions_per_category():
    for category in QUIZ_CATEGORIES:
        count = sum(1 for question in QUIZ_QUESTIONS if question.category == category)
        assert count >= 8, f"دستهٔ {category} فقط {count} پرسش دارد"


def test_bank_questions_are_well_formed():
    seen_ids = set()
    for question in QUIZ_QUESTIONS:
        assert isinstance(question, QuizQuestion)
        assert question.qid not in seen_ids
        seen_ids.add(question.qid)
        assert len(question.options) == 4
        assert len(set(question.options)) == 4
        assert 0 <= question.correct <= 3
        assert question.text.strip()
        assert question.explanation.strip()


def test_duplicate_question_ids_are_rejected():
    question = QUIZ_QUESTIONS[0]
    with pytest.raises(ValueError, match="تکراری"):
        QuizEngine(
            state_dir=".",
            questions=(question, question),
        )


def test_invalid_question_is_rejected():
    broken = QuizQuestion(
        qid="x1",
        category="science",
        text="پرسش؟",
        options=("الف", "ب", "ج", "د"),
        correct=9,
        explanation="توضیح",
    )
    with pytest.raises(ValueError, match="پاسخ درست"):
        QuizEngine(state_dir=".", questions=(broken,))


def test_normalize_category_accepts_persian_and_english():
    assert normalize_category("science") == "science"
    assert normalize_category("تاریخ") == "history"
    assert normalize_category("  فناوری ") == "technology"
    assert normalize_category("ناموجود") is None


# ───────────────────────────── چرخهٔ دور ─────────────────────────────


def test_start_match_returns_first_round(tmp_path):
    engine = make_engine(tmp_path)
    round_ = engine.start_match(10)

    assert round_.number == 1
    assert round_.total == 5
    assert len(round_.options) == 4
    assert round_.options[round_.correct_index] == round_.correct_option
    assert round_.is_open
    assert engine.current_round(10) is round_
    assert engine.remaining_seconds(round_) == 30


def test_category_filter_keeps_questions_in_category(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=5)
    round_ = engine.start_match(11, category="history")
    assert round_.question.category == "history"


def test_unknown_category_raises(tmp_path):
    engine = make_engine(tmp_path)
    with pytest.raises(ValueError, match="دستهٔ ناشناخته"):
        engine.start_match(12, category="nonexistent")


def test_correct_answer_closes_round_and_scores(tmp_path):
    clock = FakeClock()
    engine = make_engine(tmp_path, clock=clock)
    round_ = engine.start_match(20)

    outcome = engine.answer(20, 501, "سارا", round_.correct_index)

    assert outcome.kind == "correct"
    assert outcome.display_name == "سارا"
    assert outcome.total_score == outcome.points
    # پاسخ صحیح در ابتدای زمان: ۱۰ پایه + ۱۰ سرعت + زنجیرهٔ ۰
    assert outcome.points == 20
    assert outcome.speed_bonus == 10
    assert outcome.streak == 1
    assert round_.closed
    assert round_.winner_id == 501


def test_speed_bonus_shrinks_with_elapsed_time(tmp_path):
    clock = FakeClock()
    engine = make_engine(tmp_path, clock=clock)
    round_ = engine.start_match(21)

    clock.advance(27)  # فقط ۳ ثانیه مانده → جایزهٔ سرعت ۱
    outcome = engine.answer(21, 1, "علی", round_.correct_index)

    assert outcome.kind == "correct"
    assert outcome.speed_bonus == 1
    assert outcome.points == 11


def test_wrong_answer_locks_player_for_round(tmp_path):
    engine = make_engine(tmp_path)
    round_ = engine.start_match(30)
    wrong_index = (round_.correct_index + 1) % 4

    first = engine.answer(30, 7, "رضا", wrong_index)
    assert first.kind == "wrong"
    assert first.streak == 0
    assert not round_.closed

    # تلاش دوباره با گزینهٔ درست هم پذیرفته نمی‌شود (ضد آزمون‌وخطا)
    second = engine.answer(30, 7, "رضا", round_.correct_index)
    assert second.kind == "locked"
    assert not round_.closed


def test_other_players_can_still_answer_after_wrong(tmp_path):
    engine = make_engine(tmp_path)
    round_ = engine.start_match(31)
    wrong_index = (round_.correct_index + 1) % 4

    engine.answer(31, 1, "اولی", wrong_index)
    outcome = engine.answer(31, 2, "دومی", round_.correct_index)

    assert outcome.kind == "correct"
    assert round_.winner_name == "دومی"


def test_answer_when_round_closed_reports_closed(tmp_path):
    engine = make_engine(tmp_path)
    round_ = engine.start_match(32)
    engine.answer(32, 1, "برنده", round_.correct_index)

    outcome = engine.answer(32, 2, "دیررسیده", round_.correct_index)
    assert outcome.kind == "closed"
    assert outcome.round is round_


def test_invalid_option_index_is_rejected(tmp_path):
    engine = make_engine(tmp_path)
    engine.start_match(33)
    assert engine.answer(33, 1, "الف", 9).kind == "invalid_option"


def test_answer_without_round(tmp_path):
    engine = make_engine(tmp_path)
    assert engine.answer(999, 1, "بی‌خبر", 0).kind == "no_round"


def test_expired_round_reports_zero_remaining(tmp_path):
    clock = FakeClock()
    engine = make_engine(tmp_path, clock=clock)
    round_ = engine.start_match(34, category="geography")
    clock.advance(45)
    assert engine.remaining_seconds(round_) == 0


# ───────────────────────────── زنجیرهٔ برد ─────────────────────────────


def test_streak_bonus_grows_and_resets_on_wrong(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=4)
    first = engine.start_match(40)
    assert engine.answer(40, 1, "قهرمان", first.correct_index).streak == 1
    second = engine.next_question(40)
    assert second is not None
    outcome2 = engine.answer(40, 1, "قهرمان", second.correct_index)
    assert outcome2.streak == 2 and outcome2.streak_bonus == 5

    third = engine.next_question(40)
    assert third is not None
    engine.answer(40, 2, "رقابتی", (third.correct_index + 1) % 4)
    wrong = engine.answer(40, 1, "قهرمان", (third.correct_index + 1) % 4)
    assert wrong.kind == "wrong"


def test_leaderboard_sorted_by_score(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=3)
    round_ = engine.start_match(50)
    engine.answer(50, 1, "کم", round_.correct_index)

    second = engine.next_question(50)
    engine.answer(50, 2, "زیاد١", second.correct_index)
    third = engine.next_question(50)
    engine.answer(50, 2, "زیاد١", third.correct_index)

    rows = engine.leaderboard(50)
    assert [row["name"] for row in rows] == ["زیاد١", "کم"]
    assert rows[0]["score"] > rows[1]["score"]


def test_leaderboard_empty_for_new_chat(tmp_path):
    engine = make_engine(tmp_path)
    assert engine.leaderboard(1234) == []


# ───────────────────────────── چرخهٔ مسابقه ─────────────────────────────


def test_next_question_refuses_while_round_open(tmp_path):
    engine = make_engine(tmp_path)
    engine.start_match(60)
    assert engine.next_question(60) is None


def test_next_question_after_close_increments_number(tmp_path):
    engine = make_engine(tmp_path)
    first = engine.start_match(61)
    engine.close_round(61)
    second = engine.next_question(61)

    assert second is not None
    assert second.number == 2
    assert second.question.qid != first.question.qid


def test_match_ends_after_configured_length(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=2)
    engine.start_match(62)
    engine.close_round(62)
    assert engine.next_question(62).number == 2
    engine.close_round(62)

    assert engine.next_question(62) is None
    summary = engine.match_summary(62)
    assert summary is not None and summary["finished"] is True


def test_questions_do_not_repeat_within_match(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=5, round_seconds=30)
    round_ = engine.start_match(63, category="science")
    seen = {round_.question.qid}
    engine.close_round(63)  # دور اول باید بسته شود تا پرسش بعدی ساخته شود
    while (nxt := engine.next_question(63)) is not None:
        seen.add(nxt.question.qid)
        engine.close_round(63)
    assert len(seen) == 5


def test_match_summary_lists_players_by_points(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=3)
    round_ = engine.start_match(64)
    engine.answer(64, 1, "الف", round_.correct_index)
    engine.close_round(64)
    nxt = engine.next_question(64)
    engine.answer(64, 2, "ب", nxt.correct_index)
    engine.close_round(64)

    summary = engine.match_summary(64)
    assert summary is not None
    assert summary["rounds_played"] == 2
    assert len(summary["players"]) == 2
    assert sum(row["points"] for row in summary["players"]) > 0


def test_stop_match_clears_state(tmp_path):
    engine = make_engine(tmp_path)
    engine.start_match(65)
    match = engine.stop_match(65)

    assert match is not None and match.finished
    assert engine.current_round(65) is None
    assert engine.match_state(65) is None
    assert engine.stop_match(65) is None


def test_custom_length_is_respected(tmp_path):
    engine = make_engine(tmp_path, questions_per_match=5)
    round_ = engine.start_match(66, length=8)
    assert round_.total == 8


# ───────────────────────────── ماندگاری ─────────────────────────────


def test_scores_persist_across_engine_instances(tmp_path):
    clock = FakeClock()
    engine = make_engine(tmp_path, clock=clock)
    round_ = engine.start_match(70)
    engine.answer(70, 42, "نگه‌دارنده", round_.correct_index)

    reopened = QuizEngine(state_dir=str(tmp_path), clock=clock)

    rows = reopened.leaderboard(70)
    assert len(rows) == 1
    assert rows[0]["name"] == "نگه‌دارنده"
    assert rows[0]["score"] > 0


def test_corrupt_score_file_is_ignored(tmp_path):
    (tmp_path / "quiz_scores.json").write_text("{not valid json", encoding="utf-8")
    engine = QuizEngine(state_dir=str(tmp_path))
    assert engine.leaderboard(1) == []

    # نوشتن باید فایل خراب را با دادهٔ سالم جایگزین کند
    round_ = engine.start_match(1)
    engine.answer(1, 2, "تازه‌کار", round_.correct_index)
    data = json.loads((tmp_path / "quiz_scores.json").read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert "1" in data["chats"]


def test_multiple_users_tracked_separately(tmp_path):
    engine = make_engine(tmp_path)
    round_ = engine.start_match(71)
    engine.answer(71, 1, "اول", round_.correct_index)
    engine.close_round(71)
    second = engine.next_question(71)
    engine.answer(71, 2, "دوم", second.correct_index)

    leaderboard = engine.leaderboard(71)
    assert {row["name"] for row in leaderboard} == {"اول", "دوم"}
