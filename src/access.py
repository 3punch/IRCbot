"""
کنترل دسترسی ربات: allowlist کاربران/چت‌ها، تشخیص مالک و سهمیهٔ روزانهٔ هر کاربر.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from src.config import Settings

_ID_SEPARATOR = re.compile(r"[\s,;]+")


def parse_ids(raw: str) -> frozenset[int]:
    """تبدیل رشته‌ای مثل «123, 456» به مجموعه شناسه‌های عددی.

    مقادیر خالی یا نامعتبر (مثلاً نام کاربری) نادیده گرفته می‌شوند.
    """
    ids: set[int] = set()
    for token in _ID_SEPARATOR.split(raw or ""):
        if not token:
            continue
        try:
            ids.add(int(token))
        except ValueError:
            continue
    return frozenset(ids)


def parse_nicks(raw: str) -> frozenset[str]:
    """تبدیل رشته‌ای مثل «Ali, bob» به مجموعه نام‌های مستعار IRC با حروف کوچک.

    IRC شناسهٔ عددی ندارد؛ کنترل دسترسی با نام مستعار (case-insensitive) انجام می‌شود.
    """
    return frozenset(
        token.strip().lower() for token in _ID_SEPARATOR.split(raw or "") if token.strip()
    )


@dataclass(frozen=True)
class AccessPolicy:
    """قواعد مجاز بودن کاربر/چت و اینکه چه کسی مالک ربات است."""

    allowed_user_ids: frozenset[int] = frozenset()
    allowed_chat_ids: frozenset[int] = frozenset()
    owner_user_ids: frozenset[int] = frozenset()

    @classmethod
    def from_settings(cls, settings: Settings) -> AccessPolicy:
        allowed_users = parse_ids(settings.allowed_user_ids)
        # اگر مالکی صریحاً تعیین نشده باشد، کاربران allowlist مالک در نظر گرفته می‌شوند
        owners = parse_ids(settings.owner_user_ids) or allowed_users
        return cls(
            allowed_user_ids=allowed_users,
            allowed_chat_ids=parse_ids(settings.allowed_chat_ids),
            owner_user_ids=owners,
        )

    @property
    def restricted(self) -> bool:
        """آیا allowlist برای این نصب تنظیم شده است؟"""
        return bool(self.allowed_user_ids or self.allowed_chat_ids)

    def is_allowed(self, user_id: int | None, chat_id: int | None) -> bool:
        """بدون allowlist ربات برای همه باز است؛ در غیر این صورت فقط اعضای مجاز."""
        if not self.restricted:
            return True
        if chat_id is not None and chat_id in self.allowed_chat_ids:
            return True
        return user_id is not None and user_id in self.allowed_user_ids

    def is_owner(self, user_id: int | None) -> bool:
        return user_id is not None and user_id in self.owner_user_ids


@dataclass
class DailyQuota:
    """سهمیهٔ روزانهٔ هر کاربر برای درخواست‌های مدل (صفر = بدون محدودیت)."""

    limit: int = 0
    clock: Callable[[], date] | None = None
    _day: date | None = field(default=None, init=False, repr=False)
    _used: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.clock is None:
            self.clock = lambda: datetime.now(timezone.utc).date()

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def _rollover(self) -> None:
        """با تغییر روز، شمارنده‌ها صفر می‌شوند."""
        today = self.clock()
        if today != self._day:
            self._day = today
            self._used.clear()

    def remaining(self, user_id: int | None) -> int | None:
        """سهمیهٔ باقی‌مانده کاربر (None یعنی نامحدود)."""
        if not self.enabled or user_id is None:
            return None
        self._rollover()
        return max(0, self.limit - self._used.get(user_id, 0))

    def try_consume(self, user_id: int | None) -> bool:
        """اگر سهمیه باقی باشد یک واحد مصرف می‌کند و True برمی‌گرداند."""
        if not self.enabled or user_id is None:
            return True
        self._rollover()
        used = self._used.get(user_id, 0)
        if used >= self.limit:
            return False
        self._used[user_id] = used + 1
        return True
