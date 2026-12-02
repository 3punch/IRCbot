from datetime import date

from src.access import AccessPolicy, DailyQuota, parse_ids
from src.config import Settings


def test_parse_ids_accepts_commas_spaces_and_ignores_junk():
    assert parse_ids("111,222 333;") == frozenset({111, 222, 333})
    assert parse_ids("") == frozenset()
    assert parse_ids("12, @username, x9") == frozenset({12})


def test_policy_without_allowlist_is_open():
    policy = AccessPolicy()
    assert policy.restricted is False
    assert policy.is_allowed(1, 2) is True
    assert policy.is_owner(1) is False


def test_policy_allows_listed_users_only():
    policy = AccessPolicy(allowed_user_ids=frozenset({10}))
    assert policy.restricted is True
    assert policy.is_allowed(10, 999) is True
    assert policy.is_allowed(11, 999) is False


def test_policy_allows_every_member_of_listed_chat():
    policy = AccessPolicy(allowed_chat_ids=frozenset({-100}))
    assert policy.is_allowed(12345, -100) is True
    assert policy.is_allowed(12345, -200) is False


def test_policy_owner_falls_back_to_allowlist():
    fallback = AccessPolicy.from_settings(
        Settings(allowed_user_ids="7, 8", owner_user_ids="", _env_file=None)
    )
    assert fallback.owner_user_ids == frozenset({7, 8})

    explicit = AccessPolicy.from_settings(
        Settings(allowed_user_ids="7,8", owner_user_ids="9", _env_file=None)
    )
    assert explicit.is_owner(9) is True
    assert explicit.is_owner(7) is False


def test_quota_blocks_after_limit_and_is_per_user():
    quota = DailyQuota(limit=2)
    assert quota.try_consume(1) is True
    assert quota.try_consume(1) is True
    assert quota.try_consume(1) is False
    assert quota.remaining(1) == 0
    # سهمیهٔ یک کاربر نباید سهمیهٔ کاربر دیگر را مصرف کند
    assert quota.try_consume(2) is True


def test_quota_resets_on_new_day():
    today = [date(2026, 12, 2)]
    quota = DailyQuota(limit=1, clock=lambda: today[0])
    assert quota.try_consume(5) is True
    assert quota.try_consume(5) is False

    today[0] = date(2026, 12, 3)
    assert quota.try_consume(5) is True


def test_quota_with_zero_limit_is_unlimited():
    quota = DailyQuota(limit=0)
    assert quota.try_consume(42) is True
    assert quota.remaining(42) is None
