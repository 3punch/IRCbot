"""
کنترل دسترسی ربات: allowlist کاربران/چت‌ها و تشخیص مالک.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
