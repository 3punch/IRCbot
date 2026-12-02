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

from src.config import Settings
from src.llm import chat_generate
from src.memory import MemoryManager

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

    @staticmethod
    def _chat_id_for(nick: str) -> int:
        """شناسه چت پایدار برای یک نام کاربری IRC.

        هش داخلی پایتون بین اجراهای مختلف فرآیند تصادفی است، بنابراین با ذخیره‌ی
        حافظه روی دیسک جواب نمی‌داد (با هر بار راه‌اندازی مجدد، تاریخچه گم می‌شد).
        """
        return zlib.crc32(nick.lower().encode("utf-8"))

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
            await asyncio.sleep(delay)
            delay = min(delay * 2, self.RECONNECT_MAX_DELAY)

    async def _connect_once(self) -> float:
        """یک بار اتصال، ورود به کانال و شنود پیام‌ها تا قطع‌شدن اتصال.

        مدت دوام اتصال (ثانیه) را برمی‌گرداند؛ اگر اتصال برقرار نشود استثنا بالا می‌رود.
        """
        server = self.settings.irc_server
        port = self.settings.irc_port
        nick = self.settings.irc_nickname
        channel = self.settings.irc_channel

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
            # ثبت هویت در IRC
            await self._send(f"NICK {nick}")
            await self._send(f"USER {nick} 0 * :{nick} AI Assistant")

            # ورود به کانال
            await self._send(f"JOIN {channel}")
            log.info("با موفقیت به کانال %s ملحق شدیم.", channel)

            buffer = ""
            while self._running:
                data = await self.reader.read(2048)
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
        """
        overhead = len(f"PRIVMSG {target} :".encode()) + 2 + self.SERVER_PREFIX_RESERVE
        limit = max(1, self.MAX_LINE_BYTES - overhead)

        for line in message.split("\n"):
            line = line.strip()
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
        if len(params) < 2 or params[0] != "PRIVMSG":
            return

        sender = prefix.split("!", 1)[0]
        target = params[1]
        msg_text = msg_text.strip()

        nick = self.settings.irc_nickname

        # پیام‌های خودمان را پردازش نکن (جلوگیری از حلقه پاسخ بی‌پایان)
        if sender.lower() == nick.lower():
            return

        is_pm = target.lower() == nick.lower()
        # ذکر نام باید دقیقاً نام ربات باشد، نه ابتدای یک نام طولانی‌تر
        mention = re.match(rf"@?{re.escape(nick)}(?=[\s:,!?]|$)", msg_text, re.IGNORECASE)
        is_mentioned = mention is not None

        if not (is_pm or is_mentioned):
            return

        clean_query = msg_text
        if is_mentioned:
            clean_query = msg_text[mention.end() :].lstrip(": ,").strip()

        reply_target = sender if is_pm else target
        # استفاده از شناسه پایدار نام کاربر به عنوان شناسه چت
        chat_id = self._chat_id_for(sender)

        # مدیریت دستور ریست
        if clean_query.lower() in ("!new", "!reset", "!clear"):
            self.memory.clear(chat_id)
            await self.send_privmsg(reply_target, f"{sender}: حافظه مکالمه پاک شد.")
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
            self.memory.add_assistant_message(chat_id, answer)
            await self.send_privmsg(reply_target, f"{sender}: {answer}")
        except Exception as exc:
            await self.send_privmsg(reply_target, f"{sender}: خطا در مدل - {exc}")

    async def close(self) -> None:
        """توقف کامل کلاینت و حلقهٔ اتصال مجدد، و بستن اتصال جاری."""
        self._stopped = True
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
