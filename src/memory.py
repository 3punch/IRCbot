"""
مدیریت حافظه تاریخچه گفتگوها (Multi-turn Context Memory).
هر کاربر/چت تاریخچه مستقل خود را دارد و با رسیدن به سقف، پیام‌های قدیمی آرشیو می‌شوند.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.moods import get_mood
from src.personas import PERSONAS, get_persona

log = logging.getLogger("bot.memory")


@dataclass
class ChatMessage:
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


# سقف تعداد واقعیت‌های ماندگار هر گفتگو (جلوگیری از تورم پرامپت سیستم)
MAX_FACTS_PER_SESSION = 20


@dataclass
class ChatSession:
    chat_id: int
    persona_id: str = "general"
    custom_system_prompt: str | None = None
    model_override: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)
    # واقعیت‌های ماندگاری که کاربر با /remember ذخیره کرده است
    facts: list[str] = field(default_factory=list)
    # مزاج فعال (لایهٔ سبک روی شخصیت)؛ "none" یعنی بی‌اثر
    mood_id: str = "none"
    # خلاصهٔ فشردهٔ گفتگوهای قدیمی (توسط خلاصه‌سازی خودکار پر می‌شود)
    summary: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class MemoryManager:
    """مدیریت تاریخچه‌های چت با قابلیت ذخیره‌سازی محلی و بازیابی."""

    def __init__(
        self,
        state_dir: str = ".state",
        max_turns: int = 15,
        max_saved_sessions: int = 5000,
        default_persona: str = "general",
    ):
        self.state_dir = Path(state_dir)
        self.file_path = self.state_dir / "chat_memory.json"
        self.max_turns = max_turns
        # سقف تعداد نشست‌های ماندگار روی دیسک (۰ = بدون سقف)؛ از این پس،
        # نشست‌های کم‌کارآمدترین هنگام ذخیره حذف می‌شوند تا فایل حافظه بی‌حد رشد نکند.
        self.max_saved_sessions = max_saved_sessions
        # شخصیت پیش‌فرض نوبت‌های تازه؛ نامعتبر بودن آن به «general» برمی‌گردد
        if default_persona in PERSONAS:
            self.default_persona = default_persona
        else:
            log.warning(
                "شخصیت پیش‌فرض «%s» وجود ندارد؛ از «general» استفاده می‌شود.",
                default_persona,
            )
            self.default_persona = "general"
        self._lock = threading.Lock()
        self._sessions: dict[int, ChatSession] = {}
        self._load()

    def _new_session(self, chat_id: int) -> ChatSession:
        """ساخت نشست تازه با شخصیت پیش‌فرض پیکربندی‌شده."""
        return ChatSession(chat_id=chat_id, persona_id=self.default_persona)

    def _load(self) -> None:
        """بارگذاری تاریخچه‌ها از دیسک."""
        if not self.file_path.exists():
            return
        try:
            with open(self.file_path, encoding="utf-8") as f:
                raw_data = json.load(f)
        except Exception as exc:
            log.warning("بارگذاری حافظه گفتگوها با خطا مواجه شد: %s", exc)
            return

        if not isinstance(raw_data, dict):
            log.warning("ساختار فایل حافظه نامعتبر است؛ از تاریخچه خالی استفاده می‌شود.")
            return

        restored = 0
        for chat_id_str, sess_data in raw_data.items():
            # یک جلسه خراب نباید کل تاریخچه را از بین ببرد
            try:
                if not isinstance(sess_data, dict):
                    continue
                chat_id = int(chat_id_str)
                msgs: list[ChatMessage] = []
                raw_messages = sess_data.get("messages")
                if isinstance(raw_messages, list):
                    for m in raw_messages:
                        if not isinstance(m, dict):
                            continue
                        # فقط نقش‌های مجاز؛ جلوگیری از تزریق پیام سیستمی از فایل دستکاری‌شده
                        role = m.get("role")
                        content = m.get("content")
                        if role not in ("user", "assistant") or not isinstance(content, str):
                            continue
                        timestamp = m.get("timestamp")
                        msgs.append(
                            ChatMessage(
                                role=role,
                                content=content,
                                timestamp=timestamp if isinstance(timestamp, str) else "",
                            )
                        )
                msgs = msgs[-(self.max_turns * 2) :]
                raw_facts = sess_data.get("facts") or []
                facts: list[str] = []
                if isinstance(raw_facts, list):
                    for item in raw_facts:
                        if isinstance(item, str):
                            fact = item.strip()
                            if fact and fact not in facts:
                                facts.append(fact)
                        if len(facts) >= MAX_FACTS_PER_SESSION:
                            break
                persona_id = sess_data.get("persona_id", self.default_persona)
                if not isinstance(persona_id, str) or persona_id not in PERSONAS:
                    persona_id = self.default_persona
                mood_id = sess_data.get("mood_id", "none")
                mood_id = get_mood(mood_id if isinstance(mood_id, str) else "none").id
                custom_prompt = sess_data.get("custom_system_prompt")
                model_override = sess_data.get("model_override")
                summary = sess_data.get("summary", "")
                created_at = sess_data.get("created_at", "")
                updated_at = sess_data.get("updated_at", "")
                self._sessions[chat_id] = ChatSession(
                    chat_id=chat_id,
                    persona_id=persona_id,
                    custom_system_prompt=(
                        custom_prompt if isinstance(custom_prompt, str) else None
                    ),
                    model_override=model_override if isinstance(model_override, str) else None,
                    messages=msgs,
                    facts=facts,
                    mood_id=mood_id,
                    summary=summary if isinstance(summary, str) else "",
                    created_at=created_at if isinstance(created_at, str) else "",
                    updated_at=updated_at if isinstance(updated_at, str) else "",
                )
                restored += 1
            except Exception as exc:
                log.warning("بازیابی جلسه «%s» ممکن نبود و نادیده گرفته شد: %s", chat_id_str, exc)

        log.info("تعداد %d جلسه چت از دیسک بازیابی شد.", restored)

    def _evict_old_sessions(self) -> None:
        """حذف نشست‌های کم‌کارآمدترین هنگام عبور از سقف نگهداری (جلوگیری از رشد بی‌حد فایل)."""
        if self.max_saved_sessions <= 0:
            return
        if len(self._sessions) <= self.max_saved_sessions:
            return
        # مرتب‌سازی با رشتهٔ ISO-8601 معتبر است؛ نشست‌های بی‌تاریخ در وهلهٔ اول حذف می‌شوند
        ordered = sorted(
            self._sessions.values(),
            key=lambda s: s.updated_at or s.created_at,
            reverse=True,
        )
        keep = {session.chat_id for session in ordered[: self.max_saved_sessions]}
        removed = [cid for cid in self._sessions if cid not in keep]
        for cid in removed:
            del self._sessions[cid]
        log.info(
            "سقف %d نشست حافظه پر شد؛ %d نشست قدیمی حذف شد.",
            self.max_saved_sessions,
            len(removed),
        )

    def _save(self) -> None:
        """ذخیره‌سازی تاریخچه‌ها روی دیسک به صورت امن و اتمیک.

        فایل موقت یکتا در هر نوشتن ساخته می‌شود تا دو فرایند هم‌زمان (تلگرام و وب)
        روی یک فایل موقت مشترک با هم تداخل نکنند. پوشه و فایل فقط برای کاربر
        جاری قابل خواندن‌اند چون حافظهٔ گفتگو دادهٔ خصوصی است.
        """
        temp_name: str | None = None
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self.state_dir, 0o700)
            self._evict_old_sessions()
            export_data = {}
            for chat_id, sess in self._sessions.items():
                export_data[str(chat_id)] = {
                    "chat_id": sess.chat_id,
                    "persona_id": sess.persona_id,
                    "custom_system_prompt": sess.custom_system_prompt,
                    "model_override": sess.model_override,
                    "facts": sess.facts,
                    "mood_id": sess.mood_id,
                    "summary": sess.summary,
                    "created_at": sess.created_at,
                    "updated_at": sess.updated_at,
                    "messages": [
                        {"role": m.role, "content": m.content, "timestamp": m.timestamp}
                        for m in sess.messages[-(self.max_turns * 2) :]
                    ],
                }
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.state_dir,
                prefix=".chat_memory-",
                suffix=".tmp",
                delete=False,
            ) as f:
                temp_name = f.name
                json.dump(export_data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            with contextlib.suppress(OSError):
                os.chmod(temp_name, 0o600)
            Path(temp_name).replace(self.file_path)
            temp_name = None
        except Exception as exc:
            log.warning("ذخیره حافظه روی دیسک با خطا مواجه شد: %s", exc)
        finally:
            if temp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(temp_name)

    def get_or_create_session(self, chat_id: int) -> ChatSession:
        with self._lock:
            if chat_id not in self._sessions:
                self._sessions[chat_id] = self._new_session(chat_id)
            return self._sessions[chat_id]

    def add_user_message(self, chat_id: int, content: str) -> None:
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.messages.append(ChatMessage(role="user", content=content))
            session.updated_at = datetime.now(UTC).isoformat()
            self._prune(session)
            self._save()

    def add_assistant_message(self, chat_id: int, content: str) -> None:
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.messages.append(ChatMessage(role="assistant", content=content))
            session.updated_at = datetime.now(UTC).isoformat()
            self._prune(session)
            self._save()

    def _prune(self, session: ChatSession) -> None:
        """محدود کردن سابقه گفتگو به سقف تعیین شده (پنجره لغزان)."""
        max_msgs = self.max_turns * 2
        if len(session.messages) > max_msgs:
            session.messages = session.messages[-max_msgs:]

    def clear(self, chat_id: int) -> None:
        """پاک‌کردن تاریخچه پیام‌های یک چت (آغاز موضوع جدید)."""
        with self._lock:
            if chat_id in self._sessions:
                self._sessions[chat_id].messages.clear()
                self._sessions[chat_id].updated_at = datetime.now(UTC).isoformat()
                self._save()

    def set_persona(self, chat_id: int, persona_id: str) -> None:
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.persona_id = persona_id
            session.custom_system_prompt = None
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()

    def set_custom_prompt(self, chat_id: int, prompt: str) -> None:
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.custom_system_prompt = prompt
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()

    def set_mood(self, chat_id: int, mood_id: str) -> str:
        """تنظیم مزاج چت؛ شناسهٔ معتبرِ نهایی (پس از اعتبارسنجی) را برمی‌گرداند."""
        mood = get_mood(mood_id)  # ناشناخته → "none"
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.mood_id = mood.id
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return mood.id

    def get_mood(self, chat_id: int) -> str:
        with self._lock:
            session = self._sessions.get(chat_id)
            return session.mood_id if session else "none"

    def set_summary(self, chat_id: int, summary: str) -> None:
        """ذخیرهٔ خلاصهٔ فشردهٔ گفتگوهای قدیمی."""
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.summary = summary.strip()
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()

    def get_summary(self, chat_id: int) -> str:
        with self._lock:
            session = self._sessions.get(chat_id)
            return session.summary if session else ""

    def get_condensable_messages(self, chat_id: int, keep_recent: int) -> list[ChatMessage]:
        """برداشتن و بازگرداندن پیام‌های قدیمی (آن‌چه از آخرین keep_recent پیام است).

        این پیام‌ها از تاریخچه حذف می‌شوند تا دوباره خلاصه نشوند؛ فراخوان
        (summarizer) آن‌ها را به متن فشرده تبدیل و با set_summary ذخیره می‌کند.
        """
        with self._lock:
            session = self._sessions.get(chat_id)
            if not session:
                return []
            if len(session.messages) <= keep_recent:
                return []
            condensable = (
                session.messages[:-keep_recent] if keep_recent > 0 else list(session.messages)
            )
            session.messages = session.messages[-keep_recent:] if keep_recent > 0 else []
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return condensable

    def set_model(self, chat_id: int, model_name: str | None) -> None:
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            session.model_override = model_name
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()

    def get_model(self, chat_id: int, default_model: str) -> str:
        with self._lock:
            session = self._sessions.get(chat_id)
            if session and session.model_override:
                return session.model_override
            return default_model

    def get_messages_for_llm(self, chat_id: int) -> list[dict]:
        """آماده‌سازی آرایه پیام‌ها برای ارسال به Ollama (شامل پرامپت سیستم و سوابق)."""
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))

            if session.custom_system_prompt:
                system_text = session.custom_system_prompt
            else:
                persona = get_persona(session.persona_id)
                system_text = persona.system_prompt

            if session.facts:
                system_text += (
                    "\n\nاطلاعات ماندگاری که کاربر دربارهٔ خود ذخیره کرده است؛ "
                    "همیشه در پاسخ‌ها به آن‌ها احترام بگذار:\n"
                    + "\n".join(f"- {fact}" for fact in session.facts)
                )

            mood = get_mood(session.mood_id)
            if mood.prompt_modifier:
                system_text += f"\n\n{mood.prompt_modifier}"

            if session.summary:
                system_text += (
                    "\n\nخلاصهٔ گفتگوهای گذشتهٔ این چت (برای پیوستگی زمینه؛ "
                    "بدون اینکه عیناً آن را تکرار کنی):\n" + session.summary
                )

            formatted: list[dict] = [{"role": "system", "content": system_text}]

            for msg in session.messages:
                formatted.append({"role": msg.role, "content": msg.content})

            return formatted

    def get_history(self, chat_id: int) -> list[ChatMessage]:
        """کپی تاریخچه پیام‌های چت (برای خروجی گرفتن به صورت فایل)."""
        with self._lock:
            session = self._sessions.get(chat_id)
            return list(session.messages) if session else []

    def remove_last_turn(self, chat_id: int) -> int:
        """حذف آخرین نوبت گفتگو (پیام کاربر و پاسخ دستیار)؛ تعداد پیام‌های حذف‌شده."""
        with self._lock:
            session = self._sessions.get(chat_id)
            if not session or not session.messages:
                return 0

            removed = 0
            if session.messages[-1].role == "assistant":
                session.messages.pop()
                removed += 1
            if session.messages and session.messages[-1].role == "user":
                session.messages.pop()
                removed += 1

            if removed:
                session.updated_at = datetime.now(UTC).isoformat()
                self._save()
            return removed

    def pop_last_user_message(self, chat_id: int) -> bool:
        """حذف پیام کاربر در صورتی که آخرین پیام تاریخچه باشد.

        برای واگرد نوبت ناموفق استفاده می‌شود: اگر مدل به هیچ‌وجه پاسخ نداد،
        پرسش بی‌پاسخ در حافظه نماند تا گفتگوی بعدی با زمینهٔ آلوده ادامه نیابد.
        """
        with self._lock:
            session = self._sessions.get(chat_id)
            if not session or not session.messages:
                return False
            if session.messages[-1].role != "user":
                return False
            session.messages.pop()
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return True

    # ---------------------------------------------------------------- حافظهٔ ماندگار (/remember)

    def add_fact(self, chat_id: int, fact: str) -> str:
        """ذخیرهٔ یک واقعیت ماندگار؛ وضعیت: added | duplicate | full"""
        fact = fact.strip()
        with self._lock:
            session = self._sessions.setdefault(chat_id, self._new_session(chat_id))
            if fact in session.facts:
                return "duplicate"
            if len(session.facts) >= MAX_FACTS_PER_SESSION:
                return "full"
            session.facts.append(fact)
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return "added"

    def forget_fact(self, chat_id: int, key: str) -> str | None:
        """حذف واقعیت با شمارهٔ (۱-based) یا تطبیق دقیق متن؛ متن حذف‌شده یا None."""
        key = key.strip()
        with self._lock:
            session = self._sessions.get(chat_id)
            if not session or not session.facts:
                return None
            target: str | None = None
            if key.isdigit():
                index = int(key)
                if 1 <= index <= len(session.facts):
                    target = session.facts[index - 1]
            if target is None and key in session.facts:
                target = key
            if target is None:
                return None
            session.facts.remove(target)
            session.updated_at = datetime.now(UTC).isoformat()
            self._save()
            return target

    def get_facts(self, chat_id: int) -> list[str]:
        with self._lock:
            session = self._sessions.get(chat_id)
            return list(session.facts) if session else []

    def get_stats(self, chat_id: int) -> dict:
        """دریافت وضعیت و آمار گفتگوی فعلی کاربر."""
        with self._lock:
            session = self._sessions.get(chat_id)
            if not session:
                return {
                    "turns": 0,
                    "messages_count": 0,
                    "persona_id": self.default_persona,
                    "model_override": None,
                    "has_custom_prompt": False,
                }
            user_msgs = sum(1 for m in session.messages if m.role == "user")
            return {
                "turns": user_msgs,
                "messages_count": len(session.messages),
                "persona_id": session.persona_id,
                "model_override": session.model_override,
                "has_custom_prompt": bool(session.custom_system_prompt),
                "mood_id": session.mood_id,
                "has_summary": bool(session.summary),
            }

    def list_sessions(self) -> list[dict]:
        """خلاصهٔ همهٔ نشست‌ها برای نمایش در داشبورد وب (بدون افشای متن پیام‌ها)."""
        with self._lock:
            summaries = []
            for chat_id, sess in self._sessions.items():
                summaries.append(
                    {
                        "chat_id": chat_id,
                        "persona_id": sess.persona_id,
                        "model_override": sess.model_override,
                        "mood_id": sess.mood_id,
                        "turns": sum(1 for m in sess.messages if m.role == "user"),
                        "messages_count": len(sess.messages),
                        "facts": list(sess.facts),
                        "has_summary": bool(sess.summary),
                        "updated_at": sess.updated_at,
                    }
                )
            summaries.sort(key=lambda s: s.get("updated_at") or "", reverse=True)
            return summaries
