"""
کلاینت ناهمگام (Async) برای پروتکل استاندارد IRC (Internet Relay Chat).
اتصال مستقیم با کتابخانه استاندارد پایتون (asyncio) بدون نیاز به وابستگی‌های خارجی.
"""

from __future__ import annotations

import asyncio
import logging
import re
import ssl
import zlib

from src.access import parse_nicks
from src.config import Settings
from src.formatter import tidy_markdown
from src.jokes import pick_joke
from src.llm import chat_generate
from src.memory import MAX_FACTS_PER_SESSION, MemoryManager
from src.moods import get_mood, list_moods, random_mood
from src.quiz import (
    QUIZ_CATEGORIES,
    QuizEngine,
    QuizRound,
    normalize_category,
    to_persian_digits,
)

log = logging.getLogger("bot.irc")

# پیام‌های خالی که مدل نباید بدون متن دریافت کند
EMPTY_QUERY_REPLY = "بله؟ در خدمتم، سوالت را بنویس."


class IRCClient:
    """کلاینت IRC برای پاسخگویی به چت‌ها با استفاده از موتور LLM."""

    # تأخیر اولیه و سقف backoff بین تلاش‌های اتصال مجدد (ثانیه)
    RECONNECT_INITIAL_DELAY = 5.0
    RECONNECT_MAX_DELAY = 300.0
    # اتصالی که کمتر از این مدت دوام بیاورد «پایدار» حساب نمی‌شود و backoff صفر نمی‌شود
    RECONNECT_STABLE_SECONDS = 60.0
    # مهلت پذیرش ثبت‌نام توسط سرور (دریافت 001)؛ پس از آن اتصال مجدد تلاش می‌شود
    REGISTER_TIMEOUT = 30.0
    # تعداد تلاش‌ها برای انتخاب نام مستعار جایگزین هنگام تداخل (433)
    NICK_ROTATION_ATTEMPTS = 5

    # سقف سخت خط در پروتکل IRC: ۵۱۲ بایت شامل CRLF
    MAX_LINE_BYTES = 512
    # جا برای پیشوندی که سرور هنگام بازپخش به خط اضافه می‌کند (:nick!ident@host)
    SERVER_PREFIX_RESERVE = 64
    # مکث بین خطوط پیاپی تا سرور آن را flood حساب نکند
    SEND_DELAY = 0.5

    def __init__(self, settings: Settings, memory: MemoryManager):
        self.settings = settings
        self.memory = memory
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self._running = False
        self._stopped = False
        # نام مستعار فعال؛ در صورت تداخل (433) با پسوناد جایگزین می‌شود
        self.nick = settings.irc_nickname
        # فهرست سفید نام‌های مستعار IRC (خالی = ربات برای همه باز است)
        self.allowed_nicks = parse_nicks(settings.irc_allowed_nicks)
        # سیگنال تکمیل ثبت‌نام روی سرور (دریافت 001)؛ برای هر اتصال جدید بازنشانی می‌شود
        self._registered = asyncio.Event()
        # با close() فعال می‌شود تا انتظار backoff فوراً قطع شود
        self._stop_event = asyncio.Event()
        self._nick_attempts = 0
        # آخرین جوک گفته‌شده تا !joke پشت‌سرهم تکراری نباشد
        self._last_joke: str | None = None
        # موتور مسابقهٔ دانش (همان جدول امتیازِ تلگرام) و دور در جریان هر کانال
        self.quiz = QuizEngine(
            state_dir=self.settings.state_dir,
            round_seconds=self.settings.quiz_round_seconds,
            questions_per_match=self.settings.quiz_questions,
        )
        self._quiz_channels: dict[str, QuizRound] = {}

    @staticmethod
    def _chat_id_for(nick: str) -> int:
        """شناسه چت پایدار برای یک نام کاربری IRC.

        هش داخلی پایتون بین اجراهای مختلف فرآیند تصادفی است، بنابراین با ذخیره‌ی
        حافظه روی دیسک جواب نمی‌داد (با هر بار راه‌اندازی مجدد، تاریخچه گم می‌شد).
        """
        return zlib.crc32(nick.lower().encode("utf-8"))

    def _handle_memory_command(self, query: str, chat_id: int) -> str | None:
        """دستورهای حافظهٔ ماندگار (!remember/!memories/!forget)؛ پاسخ یا None."""
        parts = query.split(None, 1)
        command = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        if command == "!remember":
            if not rest:
                return "استفاده: !remember متن — این نکته در همهٔ گفتگوهای آینده به یاد می‌ماند."
            status = self.memory.add_fact(chat_id, rest)
            if status == "duplicate":
                return "این واقعیت قبلاً ذخیره شده است."
            if status == "full":
                return f"سقف {MAX_FACTS_PER_SESSION} واقعیت ماندگار پر است؛ با !forget قدیمی‌ها را پاک کنید."
            return f"🧠 ذخیره شد: «{rest}»"

        if command == "!memories":
            facts = self.memory.get_facts(chat_id)
            if not facts:
                return "هنوز واقعیت ماندگاری ذخیره نشده است؛ با !remember متن اضافه کنید."
            listing = " | ".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
            return f"حافظهٔ ماندگار: {listing}"

        if command == "!forget":
            if not rest:
                return "استفاده: !forget شماره (از !memories) یا متن دقیق"
            removed = self.memory.forget_fact(chat_id, rest)
            if removed is None:
                return "این مورد در حافظهٔ ماندگار پیدا نشد."
            return f"🗑️ حذف شد: «{removed}»"

        return None

    def _handle_mood_command(self, query: str, chat_id: int) -> str | None:
        """دستور حالت مزاج (!mood)؛ پاسخ یا None اگر دستور نبود."""
        parts = query.split(None, 1)
        if not parts or parts[0].lower() != "!mood":
            return None
        rest = parts[1].strip() if len(parts) > 1 else ""
        current = get_mood(self.memory.get_mood(chat_id))

        if not rest:
            listing = " | ".join(f"{m.icon} {m.id} ({m.name})" for m in list_moods())
            return f"🎭 مزاج‌ها: {listing} — فعلی: {current.icon} {current.name}. استفاده: !mood poetic | !mood random | !mood none"

        key = rest.lower()
        if key in ("random", "تصادفی"):
            mood = random_mood(exclude=None if current.id == "none" else current.id)
        elif key in ("none", "عادی", "حذف", "off"):
            self.memory.set_mood(chat_id, "none")
            return "😐 حالت مزاج خاموش شد؛ لحن پیش‌فرض برگشت."
        else:
            mood = next((m for m in list_moods() if m.id == key or m.name == rest), None)
            if mood is None:
                return "🤷 این مزاج وجود ندارد؛ فهرست را با !mood ببینید."

        self.memory.set_mood(chat_id, mood.id)
        return f"{mood.icon} مزاج عوض شد: {mood.name} — {mood.description}"

    def _handle_quiz_command(self, query: str, channel: str, sender: str) -> str | None:
        """مسابقهٔ دانش در IRC: !quiz، !quiz 2 (پاسخ)، !quiz top، !quiz stop."""
        parts = query.split()
        command = parts[0].lower() if parts else ""
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        # شناسهٔ چت برای امتیاز: هر کانال یک جدول دارد
        chat_id = self._chat_id_for(channel)
        current = self._quiz_channels.get(channel)

        if command == "!quiz" and arg and current is not None and current.is_open:
            # پاسخ به دور جاری با شماره (۱ تا ۴)
            if arg.isdigit() and 1 <= int(arg) <= 4:
                outcome = self.quiz.answer(chat_id, self._chat_id_for(sender), sender, int(arg) - 1)
                if outcome.kind == "correct":
                    self._quiz_channels.pop(channel, None)
                    return (
                        f"✅ {sender} درست زد! +{outcome.points} امتیاز "
                        f"(کل: {outcome.total_score}) — پاسخ: {outcome.correct_text}"
                    )
                if outcome.kind == "wrong":
                    return f"❌ {sender} اشتباه زد؛ پاسخ درست رو نگه داریم برای بقیه!"
                if outcome.kind == "locked":
                    return f"{sender}، تو در این پرسش جواب دادی؛ پرسش بعدی رو صبر کن."
                return None

        if not command.startswith("!quiz"):
            return None

        if arg in ("top", "جدول", "leaderboard"):
            rows = self.quiz.leaderboard(chat_id, limit=5)
            if not rows:
                return "🏆 هنوز امتیازی ثبت نشده؛ با !quiz شروع کن!"
            listing = " | ".join(
                f"{i}. {row['name']} ({row['score']})" for i, row in enumerate(rows, 1)
            )
            return f"🏆 جدول امتیاز: {listing}"

        if arg in ("stop", "end", "پایان"):
            match = self.quiz.stop_match(chat_id)
            self._quiz_channels.pop(channel, None)
            if match is None:
                return "مسابقه‌ای در جریان نیست؛ با !quiz شروع کن."
            return "⏹ مسابقهٔ دانش تمام شد."

        # شروع مسابقه (با دستهٔ اختیاری)
        category = normalize_category(arg) if arg else None
        if arg and category is None and not arg.isdigit():
            names = " | ".join(f"{c.icon} {c.id}" for c in QUIZ_CATEGORIES.values())
            return f"دستهٔ ناشناخته. دسته‌ها: {names}"
        length = int(arg) if arg.isdigit() else None
        round_ = self.quiz.start_match(chat_id, category=category, length=length)
        self._quiz_channels[channel] = round_
        options = " | ".join(f"{i}. {opt}" for i, opt in enumerate(round_.options, 1))
        title = f"🧠 پرسش {to_persian_digits(round_.number)} از {to_persian_digits(round_.total)}"
        if category:
            title += f" ({QUIZ_CATEGORIES[category].name})"
        return f"{title}: {round_.question.text} — {options} — !quiz <شمارهٔ گزینه> برای پاسخ"

    async def connect_and_run(self) -> None:
        """اتصال به سرور IRC و تلاش دوباره با backoff تا زمان توقف صریح."""
        delay = self.RECONNECT_INITIAL_DELAY
        while not self._stopped:
            try:
                connected_for = await self._connect_once()
            except Exception as exc:
                # CancelledError زیرکلاس Exception نیست و همین‌جا بالا می‌رود
                log.warning("اتصال با سرور IRC برقرار نشد: %s", exc)
                connected_for = 0.0

            if self._stopped:
                break

            # فقط اتصال پایدار backoff را به کمترین مقدار برمی‌گرداند؛ سروری که
            # بلافاصله قطع می‌کند نباید باعث حلقهٔ اتصال پشت‌سرهم شود
            if connected_for >= self.RECONNECT_STABLE_SECONDS:
                delay = self.RECONNECT_INITIAL_DELAY

            log.info("تلاش دوباره برای اتصال IRC پس از %.0f ثانیه...", delay)
            await self._interruptible_sleep(delay)
            delay = min(delay * 2, self.RECONNECT_MAX_DELAY)

    async def _interruptible_sleep(self, seconds: float) -> None:
        """خواب backoff که با فراخوانی close() بی‌درنگ بیدار می‌شود."""
        sleep_task = asyncio.ensure_future(asyncio.sleep(seconds))
        stop_task = asyncio.ensure_future(self._stop_event.wait())
        try:
            await asyncio.wait({sleep_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (sleep_task, stop_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sleep_task, stop_task, return_exceptions=True)

    async def _connect_once(self) -> float:
        """یک بار اتصال، ورود به کانال و شنود پیام‌ها تا قطع‌شدن اتصال.

        مدت دوام اتصال (ثانیه) را برمی‌گرداند؛ اگر اتصال برقرار نشود استثنا بالا می‌رود.
        """
        server = self.settings.irc_server
        port = self.settings.irc_port

        # بازنشانی وضعیت ثبت‌نام برای هر تلاش اتصال تازه
        self.nick = self.settings.irc_nickname
        self._nick_attempts = 0
        self._registered.clear()

        ssl_context = ssl.create_default_context() if self.settings.irc_use_tls else None
        log.info(
            "در حال اتصال به سرور IRC در %s:%d%s ...",
            server,
            port,
            " (TLS)" if ssl_context else "",
        )
        self.reader, self.writer = await asyncio.open_connection(server, port, ssl=ssl_context)
        connected_at = asyncio.get_running_loop().time()

        pending: asyncio.Queue[str] = asyncio.Queue()
        handler = asyncio.create_task(self._process_lines(pending))

        try:
            self._running = True
            # ثبت هویت در IRC. JOIN عمداً همین‌جا ارسال نمی‌شود؛ روی شبکه‌هایی که
            # ثبت‌نام را دیر تأیید می‌کنند یا نام مستعار رزرو شده است (433)،
            # JOIN زودهنگام بی‌صدا نادیده گرفته می‌شود و ربات تا ابد در کانال نمی‌ماند.
            # ارسال JOIN به تأیید ثبت‌نام (001) موکول شده و در _handle_line انجام می‌شود.
            await self._send(f"NICK {self.nick}")
            await self._send(f"USER {self.nick} 0 * :{self.nick} AI Assistant")

            buffer = ""
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.REGISTER_TIMEOUT
            while self._running:
                if self._registered.is_set():
                    data = await self.reader.read(2048)
                else:
                    # تا پیش از تأیید ثبت‌نام، اگر سرور ساکت بماند اتصال را می‌بندیم
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise ConnectionError(
                            f"سرور IRC در {self.REGISTER_TIMEOUT:.0f} ثانیه ثبت‌نام را تأیید نکرد."
                        )
                    try:
                        data = await asyncio.wait_for(self.reader.read(2048), timeout=remaining)
                    except asyncio.TimeoutError as exc:
                        raise ConnectionError(
                            f"سرور IRC در {self.REGISTER_TIMEOUT:.0f} ثانیه ثبت‌نام را تأیید نکرد."
                        ) from exc
                if not data:
                    log.warning("اتصال IRC قطع شد؛ تلاش برای اتصال مجدد...")
                    break

                buffer += data.decode("utf-8", errors="replace")
                lines = buffer.split("\r\n")
                buffer = lines.pop()

                for line in lines:
                    # PING باید همان لحظه پاسخ بگیرد؛ اگر پشت یک فراخوانی طولانی LLM
                    # در صف بیفتد، سرور در اثنای پاسخ‌گویی اتصال را قطع می‌کند و
                    # پاسخ کاربر گم می‌شود. بقیهٔ خط‌ها به ترتیب و جدا پردازش می‌شوند.
                    if line.startswith("PING"):
                        await self._handle_line(line)
                    else:
                        pending.put_nowait(line)

            return asyncio.get_running_loop().time() - connected_at
        finally:
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)
            await self._close_connection()

    async def _process_lines(self, pending: asyncio.Queue[str]) -> None:
        """پردازش به‌ترتیب خط‌های صف‌شده، بدون بلوکه‌کردن حلقهٔ خواندن سوکت."""
        while True:
            line = await pending.get()
            try:
                await self._handle_line(line)
            except Exception as exc:
                # یک پیام خراب نباید کل پردازش‌کننده را متوقف کند
                log.error("خطا در پردازش خط IRC: %s", exc)

    async def _send(self, message: str) -> None:
        if self.writer:
            self.writer.write(f"{message}\r\n".encode())
            await self.writer.drain()

    async def _rotate_nick(self) -> None:
        """هشدار 433: نام مستعار در حال استفاده است؛ با پسوند عددی جایگزین تلاش کن.

        بدون این کار، ربات با نام رزرو‌شده باقی می‌ماند، 001 هرگز نمی‌رسد،
        JOIN ارسال نمی‌شود و ربات عملاً کر و لال می‌ماند.
        """
        self._nick_attempts += 1
        if self._nick_attempts > self.NICK_ROTATION_ATTEMPTS:
            log.error(
                "برای نام مستعار «%s» جایگزینی پیدا نشد؛ منتظر پایان مهلت ثبت‌نام می‌مانیم.",
                self.settings.irc_nickname,
            )
            return
        self.nick = f"{self.settings.irc_nickname}_{self._nick_attempts}"
        log.warning(
            "نام مستعار «%s» قبلاً رزرو شده بود؛ تلاش با «%s».",
            self.settings.irc_nickname,
            self.nick,
        )
        await self._send(f"NICK {self.nick}")

    @staticmethod
    def _split_by_bytes(text: str, limit: int) -> list[str]:
        """تقسیم متن به تکه‌های حداکثر ``limit`` بایتی، بدون شکستن کاراکتر یونیکد."""
        chunks: list[str] = []
        current: list[str] = []
        size = 0
        for char in text:
            char_size = len(char.encode("utf-8"))
            if size + char_size > limit and current:
                chunks.append("".join(current))
                current = []
                size = 0
            current.append(char)
            size += char_size
        if current:
            chunks.append("".join(current))
        return chunks

    async def send_privmsg(self, target: str, message: str) -> None:
        """ارسال پیام به کانال یا کاربر، با تقسیم بر اساس بایت و سقف خط IRC.

        سقف ۵۱۲ بایتی، طول کامل خط (پیشوند ``PRIVMSG <target> :`` و CRLF را هم
        شامل می‌شود) را می‌سنجد؛ شمارش کاراکتری برای متن فارسی که هر کاراکترش ۲
        بایت است سقف را رد می‌کرد و سرور خط را قطع یا پیام را رد می‌کرد.

        فاصلهٔ ابتدای خطوط حفظ می‌شود تا تورفتگی بلوک‌های کد و ساختار پاسخ‌های
        قالب‌بندی‌شدهٔ مدل در IRC از بین نرود؛ فقط فاصلهٔ انتهای خط گرفته می‌شود.
        """
        overhead = len(f"PRIVMSG {target} :".encode()) + 2 + self.SERVER_PREFIX_RESERVE
        limit = max(1, self.MAX_LINE_BYTES - overhead)

        for line in message.split("\n"):
            line = line.rstrip()
            if not line:
                continue
            for chunk in self._split_by_bytes(line, limit):
                await self._send(f"PRIVMSG {target} :{chunk}")
                await asyncio.sleep(self.SEND_DELAY)

    async def _handle_line(self, line: str) -> None:
        if not line:
            return

        # پاسخ به PING سرور IRC
        if line.startswith("PING"):
            server_token = line.split(" ", 1)[1] if " " in line else ""
            if server_token:
                await self._send(f"PONG {server_token}")
            return

        # قالب پیام سرور: :<prefix> PRIVMSG <target> :<text>
        if not line.startswith(":"):
            return

        prefix, _, rest = line[1:].partition(" ")
        head, _, msg_text = rest.partition(" :")
        params = head.split()
        command = params[0] if params else ""

        # اعداد پروتکل IRC: تأیید ثبت‌نام، تداخل نام مستعار و پایان لیست اعضا
        if command == "001":  # RPL_WELCOME — ثبت‌نام کامل شد؛ حالا عضو کانال شو
            self._registered.set()
            await self._send(f"JOIN {self.settings.irc_channel}")
            return
        if command == "433":  # ERR_NICKNAMEINUSE — نام مستعار قبلاً رزرو شده است
            await self._rotate_nick()
            return
        if command == "366":  # RPL_ENDOFNAMES — ورود به کانال تمام شد
            joined = params[2] if len(params) > 2 else ""
            if joined.lower() == self.settings.irc_channel.lower():
                log.info("با موفقیت به کانال %s ملحق شدیم.", self.settings.irc_channel)
            return

        if len(params) < 2 or params[0] != "PRIVMSG":
            return

        sender = prefix.split("!", 1)[0]
        target = params[1]
        msg_text = msg_text.strip()

        # پیام‌های خودمان را پردازش نکن (جلوگیری از حلقه پاسخ بی‌پایان)
        if sender.lower() == self.nick.lower():
            return

        # کنترل دسترسی IRC: اگر فهرست سفید تنظیم شده باشد، فقط نام‌های مجاز
        if self.allowed_nicks and sender.lower() not in self.allowed_nicks:
            log.info("دسترسی IRC رد شد: کاربر «%s» در فهرست سفید نیست.", sender)
            return

        is_pm = target.lower() == self.nick.lower()
        # ذکر نام باید دقیقاً نام ربات باشد، نه ابتدای یک نام طولانی‌تر
        mention = re.match(rf"@?{re.escape(self.nick)}(?=[\s:,!?]|$)", msg_text, re.IGNORECASE)
        is_mentioned = mention is not None

        if not (is_pm or is_mentioned):
            return

        clean_query = msg_text
        if is_mentioned:
            clean_query = msg_text[mention.end() :].lstrip(": ,").strip()

        reply_target = sender if is_pm else target
        # استفاده از شناسه پایدار نام کاربر به عنوان شناسه چت
        chat_id = self._chat_id_for(sender)
        # کانال مسابقه: در پیام خصوصی، خودِ کاربر؛ در کانال، نام کانال
        quiz_channel = sender if is_pm else target

        # مدیریت دستور ریست
        if clean_query.lower() in ("!new", "!reset", "!clear"):
            self.memory.clear(chat_id)
            await self.send_privmsg(reply_target, f"{sender}: حافظه مکالمه پاک شد.")
            return

        # دستور جوک: آنی و بدون فراخوانی مدل یا سهمیه
        if clean_query.lower() == "!joke":
            self._last_joke = pick_joke(self._last_joke)
            await self.send_privmsg(reply_target, f"{sender}: {self._last_joke}")
            return

        # حافظهٔ ماندگار (!remember !memories !forget): بدون فراخوانی مدل
        memory_reply = self._handle_memory_command(clean_query, chat_id)
        if memory_reply is not None:
            await self.send_privmsg(reply_target, f"{sender}: {memory_reply}")
            return

        # حالت مزاج (!mood): بدون فراخوانی مدل و بدون مصرف سهمیه
        mood_reply = self._handle_mood_command(clean_query, chat_id)
        if mood_reply is not None:
            await self.send_privmsg(reply_target, f"{sender}: {mood_reply}")
            return

        # مسابقهٔ دانش (!quiz): بدون فراخوانی مدل و بدون مصرف سهمیه
        quiz_reply = self._handle_quiz_command(clean_query, quiz_channel, sender)
        if quiz_reply is not None:
            await self.send_privmsg(reply_target, f"{sender}: {quiz_reply}")
            return

        # ذکر بدون متن (مثلاً فقط «IRCAIBot:») نباید به مدل فرستاده شود
        if not clean_query:
            await self.send_privmsg(reply_target, f"{sender}: {EMPTY_QUERY_REPLY}")
            return

        # ذخیره و دریافت پاسخ LLM
        self.memory.add_user_message(chat_id, clean_query)
        messages = self.memory.get_messages_for_llm(chat_id)

        try:
            answer, _, _ = await chat_generate(
                host=self.settings.ollama_host,
                model=self.memory.get_model(chat_id, self.settings.model_name),
                messages=messages,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                max_tokens=self.settings.max_tokens,
                num_ctx=self.settings.num_ctx,
                timeout=self.settings.llm_timeout,
                keep_alive=self.settings.ollama_keep_alive,
                api_key=self.settings.api_key,
                api_base_url=self.settings.api_base_url,
                api_model=self.settings.api_model,
            )
            # تمیزکاری Markdown زائد/خراب مدل پیش از نمایش و ذخیره
            answer = tidy_markdown(answer)
            self.memory.add_assistant_message(chat_id, answer)
            await self.send_privmsg(reply_target, f"{sender}: {answer}")
        except Exception as exc:
            # پرسش بی‌پاسخ در حافظه نماند تا گفتگوی بعدی آلوده نشود
            self.memory.pop_last_user_message(chat_id)
            await self.send_privmsg(reply_target, f"{sender}: خطا در مدل - {exc}")

    async def close(self) -> None:
        """توقف کامل کلاینت و حلقهٔ اتصال مجدد، و بستن اتصال جاری."""
        self._stopped = True
        # بیدارکردن فوری _interruptible_sleep تا پروسه بی‌درنگ خارج شود
        self._stop_event.set()
        await self._close_connection()

    async def _close_connection(self) -> None:
        """بستن اتصال جاری بدون متوقف‌کردن حلقهٔ اتصال مجدد."""
        self._running = False
        if not self.writer:
            return
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass
        self.reader = None
        self.writer = None
