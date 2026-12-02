"""داشبورد وب IRCbot: چت جریانی در مرورگر + مدیریت نشست‌ها و حافظه.

یک محصول کامل کنار ربات تلگرام و IRC:
- چت با استریم زندهٔ پاسخ (SSE) از همان موتور LLM و حافظه
- مدیریت شخصیت‌ها و واقعیت‌های ماندگار (/remember معادل وب)
- نمایش وضعیت مدل، سرعت تولید توکن و حالت دمو وقتی مدلی در دسترس نیست
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

# توجه: ایمپورت‌های FastAPI باید در سطح ماژول باشند؛ با
# `from __future__ import annotations` فرستاده‌شدن آن‌ها به داخل تابع باعث می‌شود
# FastAPI نتواند نوع Request را حل کند و آن را پارامتر کوئری تلقی کند!
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.security.api_key import APIKeyHeader

from src.config import Settings
from src.llm import stream_generate
from src.memory import MAX_FACTS_PER_SESSION, MemoryManager
from src.personas import PERSONAS, get_persona, list_personas

log = logging.getLogger(__name__)

# شناسهٔ چت اختصاصی داشبورد وب (جدا از چت‌های تلگرام/IRC)
WEB_CHAT_ID = 999_001

# فاصلهٔ بین تکه‌های استریم در حالت دمو (ثانیه) — تست‌ها آن را صفر می‌کنند
DEMO_CHUNK_DELAY = 0.03

# طول عمر کش نتیجهٔ کاوش اولاما (ثانیه) تا هر درخواست شبکهٔ جدید نسازد
OLLAMA_PROBE_CACHE_SECONDS = 10.0

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# ============================================================ حالت دمو (بدون مدل)
_DEMO_GREETING = (
    "سلام! 👋 من **IRCbot** هستم؛ دستیار هوش مصنوعی این داشبورد.\n\n"
    "الان در **حالت نمایشی** کار می‌کنم چون مدلی در دسترس نیست — ولی معماری کامل پشتش واقعی است:\n\n"
    "- 🔴 **استریم زنده:** پاسخ‌ها تکه‌تکه و مثل واقعی تایپ می‌شوند\n"
    "- 🧠 **حافظهٔ ماندگار:** کنار همین چت، واقعیت‌ها را ذخیره و حذف کن\n"
    "- 🎭 **۹ شخصیت:** از منوی کنار، سبک پاسخ را عوض کن\n"
    "- 📊 **آمار زنده:** مدل، سرعت توکن و وضعیت نشست‌ها\n\n"
    "برای چت واقعی، `OLLAMA_HOST` را اجرا کن یا `API_KEY` بده — بقیه‌اش خودکار می‌شود!"
)

_DEMO_CODE = (
    "البته! این یک نمونهٔ کوچک پایتون است (در حالت نمایشی):\n\n"
    "```python\n"
    "def fib(n: int) -> int:\n"
    "    a, b = 0, 1\n"
    "    for _ in range(n):\n"
    "        a, b = b, a + b\n"
    "    return a\n\n"
    "print(fib(10))  # 55\n"
    "```\n\n"
    "با اتصال مدل واقعی، کد خیلی کامل‌تر و خلاقانه‌تر می‌شود. 🚀"
)

_DEMO_DEFAULT = (
    "پیامت را گرفتم! 🎯 الان **حالت نمایشی** فعال است چون مدل زبانی در دسترس نیست.\n\n"
    "همین پیام واقعی به حافظهٔ ربات رفته و در پنل کنار می‌توانی مدیریتش کنی. "
    "با روشن‌کردن Ollama (یا تنظیم `API_KEY`) دوباره بپرس تا پاسخ واقعی و هوشمند بگیری.\n\n"
    "تا آن موقع: شخصیت‌ها را عوض کن، `/remember` وب را تست کن، یا یک سؤال کدنویسی بپرس! 💡"
)


def _demo_response(message: str) -> str:
    """انتخاب پاسخ نمایشی بر اساس کلیدواژه‌های پیام کاربر."""
    lowered = message.lower()
    if re.search(r"\b(سلام|درود|های|هلو|سلام علیکم)\b|^(hi|hello|hey)\b", lowered):
        return _DEMO_GREETING
    if any(k in lowered for k in ("کد", "برنامه", "پایتون", "python", "code", "اسکریپت")):
        return _DEMO_CODE
    return _DEMO_DEFAULT


def _demo_chunks(answer: str) -> list[str]:
    """شکستن پاسخ به تکه‌های کلمه‌ای برای افکت استریم."""
    return re.findall(r"\S+\s?", answer)


async def _probe_ollama(host: str) -> bool:
    """کاوش سریع وجود یک سرور اولاما؛ خطا یعنی «در دسترس نیست»."""
    try:
        import httpx

        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{host}/api/tags")
            return response.status_code == 200
    except Exception:
        return False


# ============================================================ ساخت اپلیکیشن
def create_app(settings: Settings, memory: MemoryManager):
    """ساخت اپ FastAPI داشبورد با تنظیمات و حافظهٔ داده‌شده."""
    app = FastAPI(title="IRCbot Dashboard", docs_url=None, redoc_url=None)
    app.state.started_at = time.time()
    app.state.ollama_cache: tuple[float, bool] = (0.0, False)

    token_scheme = APIKeyHeader(name="X-Web-Token", auto_error=False)

    async def check_token(request: Request, supplied: str | None = Depends(token_scheme)) -> None:
        """محافظ اختیاری API با توکن WEB_TOKEN (خالی = باز)."""
        if not settings.web_token:
            return
        from_query = request.query_params.get("token") or ""
        if (supplied or "") != settings.web_token and from_query != settings.web_token:
            raise HTTPException(status_code=401, detail="توکن داشبورد نادرست است.")

    # ---------------------------------------------------------------- صفحهٔ اصلی
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        html_path = WEB_DIR / "index.html"
        if not html_path.exists():
            return "<h1>web/index.html پیدا نشد</h1>"
        return html_path.read_text(encoding="utf-8")

    # ---------------------------------------------------------------- وضعیت
    @app.get("/api/status", dependencies=[Depends(check_token)])
    async def status() -> dict:
        host = settings.ollama_host
        cached_at, cached_ok = app.state.ollama_cache
        if time.time() - cached_at > OLLAMA_PROBE_CACHE_SECONDS:
            cached_ok = await _probe_ollama(host)
            app.state.ollama_cache = (time.time(), cached_ok)
        persona = get_persona(memory.get_or_create_session(WEB_CHAT_ID).persona_id)
        stats = memory.get_stats(WEB_CHAT_ID)
        return {
            "model": memory.get_model(WEB_CHAT_ID, settings.model_name),
            "vision_model": settings.vision_model,
            "api_configured": bool(settings.api_key),
            "ollama_ok": cached_ok,
            "demo_mode": cached_ok is False and not settings.api_key,
            "persona": {"id": persona.id, "name": persona.name, "icon": persona.icon},
            "stats": stats,
            "uptime_seconds": round(time.time() - app.state.started_at, 1),
            "max_facts": MAX_FACTS_PER_SESSION,
        }

    # ---------------------------------------------------------------- شخصیت‌ها
    @app.get("/api/personas", dependencies=[Depends(check_token)])
    def personas() -> list[dict]:
        return [
            {"id": p.id, "name": p.name, "icon": p.icon, "description": p.description}
            for p in list_personas()
        ]

    @app.post("/api/persona", dependencies=[Depends(check_token)])
    async def set_persona(request: Request) -> dict:
        payload = await request.json()
        persona_id = str(payload.get("persona_id") or "")
        if persona_id not in PERSONAS:
            raise HTTPException(status_code=400, detail="شخصیت ناشناخته است.")
        memory.set_persona(WEB_CHAT_ID, persona_id)
        persona = get_persona(persona_id)
        return {"id": persona.id, "name": persona.name, "icon": persona.icon}

    # ---------------------------------------------------------------- تاریخچه و نشست
    @app.get("/api/history", dependencies=[Depends(check_token)])
    def history() -> list[dict]:
        session = memory.get_or_create_session(WEB_CHAT_ID)
        return [
            {"role": m.role, "content": m.content, "timestamp": m.timestamp}
            for m in session.messages
        ]

    @app.get("/api/sessions", dependencies=[Depends(check_token)])
    def sessions() -> list[dict]:
        return memory.list_sessions()

    @app.post("/api/clear", dependencies=[Depends(check_token)])
    def clear() -> dict:
        memory.clear(WEB_CHAT_ID)
        return {"ok": True, "facts_kept": memory.get_facts(WEB_CHAT_ID)}

    # ---------------------------------------------------------------- حافظهٔ ماندگار
    @app.post("/api/facts", dependencies=[Depends(check_token)])
    async def add_fact(request: Request) -> dict:
        payload = await request.json()
        fact = str(payload.get("fact") or "").strip()
        if not fact:
            raise HTTPException(status_code=400, detail="واقعیت خالی است.")
        status = memory.add_fact(WEB_CHAT_ID, fact)
        if status == "full":
            raise HTTPException(
                status_code=409,
                detail=f"سقف {MAX_FACTS_PER_SESSION} واقعیت ماندگار پر است.",
            )
        return {"status": status, "facts": memory.get_facts(WEB_CHAT_ID)}

    @app.delete("/api/facts/{key}", dependencies=[Depends(check_token)])
    def delete_fact(key: str) -> dict:
        removed = memory.forget_fact(WEB_CHAT_ID, key)
        if removed is None:
            raise HTTPException(status_code=404, detail="در حافظه پیدا نشد.")
        return {"removed": removed, "facts": memory.get_facts(WEB_CHAT_ID)}

    # ---------------------------------------------------------------- خروجیMarkdown
    @app.get("/api/export", dependencies=[Depends(check_token)])
    def export() -> Response:
        session = memory.get_or_create_session(WEB_CHAT_ID)
        lines = ["# خروجی گفتگوی IRCbot (داشبورد وب)", ""]
        if session.facts:
            lines.append("## واقعیت‌های ماندگار")
            lines.extend(f"- {fact}" for fact in session.facts)
            lines.append("")
        lines.append("## گفتگو")
        for m in session.messages:
            who = "کاربر" if m.role == "user" else "ربات"
            lines.append(f"### {who}")
            lines.append(m.content)
            lines.append("")
        content = "\n".join(lines)
        return Response(
            content=content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="ircbot-chat.md"'},
        )

    # ---------------------------------------------------------------- چت جریانی (SSE)
    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    @app.post("/api/chat", dependencies=[Depends(check_token)])
    async def chat(request: Request) -> StreamingResponse:
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="بدنهٔ JSON نامعتبر.") from None
        message = str(payload.get("message") or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="پیام خالی است.")
        if len(message) > 8000:
            raise HTTPException(status_code=400, detail="پیام بیش از ۸۰۰۰ کاراکتر است.")

        memory.add_user_message(WEB_CHAT_ID, message)
        messages = memory.get_messages_for_llm(WEB_CHAT_ID)
        model = memory.get_model(WEB_CHAT_ID, settings.model_name)

        async def event_stream():
            received: list[str] = []
            meta: dict[str, Any] = {}
            started = time.monotonic()
            try:
                async for delta in stream_generate(
                    host=settings.ollama_host,
                    model=model,
                    messages=messages,
                    temperature=settings.temperature,
                    top_p=settings.top_p,
                    max_tokens=settings.max_tokens,
                    num_ctx=settings.num_ctx,
                    timeout=settings.llm_timeout,
                    keep_alive=settings.ollama_keep_alive,
                    api_key=settings.api_key,
                    api_base_url=settings.api_base_url,
                    api_model=settings.api_model,
                    meta=meta,
                ):
                    received.append(delta)
                    yield _sse({"type": "delta", "text": delta})
                answer = "".join(received).strip() or "پاسخی از مدل دریافت نشد."
                memory.add_assistant_message(WEB_CHAT_ID, answer)
                elapsed = time.monotonic() - started
                tokens_per_sec = _tokens_per_sec(meta, elapsed)
                yield _sse({"type": "done", "demo": False, "tokens_per_sec": tokens_per_sec})
            except Exception as exc:
                if received:
                    # پاسخ نیمه‌کاره را نگه دار و خطا را جدا اعلام کن
                    memory.add_assistant_message(WEB_CHAT_ID, "".join(received))
                    log.warning("خطای جریان وب پس از %d تکه: %s", len(received), exc)
                    yield _sse({"type": "error", "text": str(exc)})
                    return
                # هیچ تکه‌ای نرسیده: مدل در دسترس نیست → حالت دمو
                log.info("مدل در دسترس نیست (%s)؛ پاسخ در حالت دمو ساخته می‌شود.", exc)
                answer = _demo_response(message)
                for chunk in _demo_chunks(answer):
                    yield _sse({"type": "delta", "text": chunk})
                    if DEMO_CHUNK_DELAY > 0:
                        await asyncio.sleep(DEMO_CHUNK_DELAY)
                memory.add_assistant_message(WEB_CHAT_ID, answer)
                yield _sse({"type": "done", "demo": True, "tokens_per_sec": 0})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _tokens_per_sec(stream_meta: dict[str, Any], elapsed: float) -> float:
    """سرعت تولید توکن بر ثانیه از آمار جریان (مشابه ربات تلگرام)."""
    eval_count = stream_meta.get("eval_count")
    if not isinstance(eval_count, int) or eval_count <= 0:
        return 0.0
    eval_duration = stream_meta.get("eval_duration")
    if isinstance(eval_duration, int) and eval_duration > 0:
        return round(eval_count / (eval_duration / 1_000_000_000), 1)
    if elapsed > 0:
        return round(eval_count / elapsed, 1)
    return 0.0
