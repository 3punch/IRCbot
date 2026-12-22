"""داشبورد وب IRCbot: چت جریانی در مرورگر + مدیریت نشست‌ها و حافظه.

یک محصول کامل کنار ربات تلگرام و IRC:
- چت با استریم زندهٔ پاسخ (SSE) از همان موتور LLM و حافظه
- مدیریت شخصیت‌ها و واقعیت‌های ماندگار (/remember معادل وب)
- نمایش وضعیت مدل، سرعت تولید توکن و حالت دمو وقتی مدلی در دسترس نیست

امنیت:
- احراز هویت اختیاری با هدر ``X-Web-Token`` (مقایسهٔ زمان‌ثابت)
- محدودیت حجم بدنه و طول فیلدها برای جلوگیری از مصرف بی‌رویهٔ حافظه/CPU
- هدرهای امنیتی (CSP، nosniff، ضدiframe) و ممنوعیت کش برای APIها
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from pathlib import Path
from typing import Any

# توجه: ایمپورت‌های FastAPI باید در سطح ماژول باشند؛ با
# `from __future__ import annotations` فرستاده‌شدن آن‌ها به داخل تابع باعث می‌شود
# FastAPI نتواند نوع Request را حل کند و آن را پارامتر کوئری تلقی کند!
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.security.api_key import APIKeyHeader
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.audio import AudioError, synthesize_speech, transcribe_audio
from src.config import Settings
from src.llm import LLMError, stream_generate
from src.memory import MAX_FACTS_PER_SESSION, MemoryManager
from src.moods import get_mood, list_moods, random_mood
from src.personas import PERSONAS, get_persona, list_personas
from src.quiz import QUIZ_CATEGORIES, QuizEngine
from src.rag import KnowledgeStore
from src.summarizer import llm_summarize_with, summarize_conversation

log = logging.getLogger(__name__)

# شناسهٔ چت اختصاصی داشبورد وب (جدا از چت‌های تلگرام/IRC)
WEB_CHAT_ID = 999_001

# فاصلهٔ بین تکه‌های استریم در حالت دمو (ثانیه) — تست‌ها آن را صفر می‌کنند
DEMO_CHUNK_DELAY = 0.03

# طول عمر کش نتیجهٔ کاوش اولاما (ثانیه) تا هر درخواست شبکهٔ جدید نسازد
OLLAMA_PROBE_CACHE_SECONDS = 10.0

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# محدودیت‌های ورودی (بایت/کاراکتر)
MAX_REQUEST_BYTES = 20 * 1024 * 1024  # سقف کلی بدنهٔ HTTP
MAX_JSON_BYTES = 512 * 1024  # سقف بدنهٔ JSON (متن دانش تا ۲۰۰ هزار کاراکتر)
MAX_STT_BYTES = 15 * 1024 * 1024
MAX_TTS_CHARS = 4096
MAX_FACT_CHARS = 500
MAX_KNOWLEDGE_TEXT_CHARS = 200_000
MAX_SOURCE_CHARS = 120
MAX_QUERY_CHARS = 2000
MIN_SEARCH_K = 1
MAX_SEARCH_K = 10

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
}


# ============================================================ حالت دمو (بدون مدل)
_DEMO_GREETING = (
    "سلام! 👋 من **IRCbot** هستم؛ دستیار هوش مصنوعی این داشبورد.\n\n"
    "الان در **حالت نمایشی** کار می‌کنم چون مدلی در دسترس نیست — ولی معماری کامل پشتش واقعی است:\n\n"
    "- 🔴 **استریم زنده:** پاسخ‌ها تکه‌تکه و مثل واقعی تایپ می‌شوند\n"
    "- 🧠 **حافظهٔ ماندگار:** کنار همین چت، واقعیت‌ها را ذخیره و حذف کن\n"
    "- 🎭 **۹ شخصیت:** از منوی کنار، سبک پاسخ را عوض کن\n"
    "- 📊 **آمار زنده:** مدل، سرعت توکن و وضعیت نشست‌ها\n\n"
    "برای چت واقعی، `OLLAMA_HOST` را اجرا کن — بقیه‌اش خودکار می‌شود!"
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
    "با روشن‌کردن Ollama دوباره بپرس تا پاسخ واقعی و هوشمند بگیری.\n\n"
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


def _with_security_headers(response: Response) -> Response:
    for key, value in SECURITY_HEADERS.items():
        response.headers.setdefault(key, value)
    return response


# ============================================================ ساخت اپلیکیشن
def create_app(settings: Settings, memory: MemoryManager) -> FastAPI:
    """ساخت اپ FastAPI داشبورد با تنظیمات و حافظهٔ داده‌شده."""
    app = FastAPI(title="IRCbot Dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.started_at = time.time()
    app.state.ollama_cache: tuple[float, bool] = (0.0, False)
    app.state.ollama_probe_lock = asyncio.Lock()
    # پایگاه دانش RAG چت وب (ایندکس متن + جست‌وجوی TF-IDF محلی)
    knowledge = KnowledgeStore(
        chunk_size=settings.rag_chunk_size, max_chunks=settings.rag_max_chunks
    )

    def quiz_engine() -> QuizEngine:
        """موتور مسابقهٔ تازه برای هر درخواست.

        ربات تلگرام و داشبورد هر دو در همان فایل `quiz_scores.json` می‌نویسند؛
        ساخت تازه (برخلاف نمونهٔ کش‌شده) تضمین می‌کند امتیازی که همین حالا در
        تلگرام ثبت شده، بی‌درنگ در داشبورد هم دیده شود.
        """
        return QuizEngine(
            state_dir=settings.state_dir,
            round_seconds=settings.quiz_round_seconds,
            questions_per_match=settings.quiz_questions,
        )

    token_scheme = APIKeyHeader(name="X-Web-Token", auto_error=False)

    async def check_token(supplied: str | None = Depends(token_scheme)) -> None:
        """محافظ اختیاری API با هدر X-Web-Token (خالی = باز).

        توکن فقط از هدر خوانده می‌شود، نه query string؛ توکن در URL در تاریخچهٔ
        مرورگر، لاگ پروکسی و Referer نشت می‌کند. مقایسه زمان‌ثابت است.
        """
        if not settings.web_token:
            return
        expected = settings.web_token.encode("utf-8")
        provided = (supplied or "").encode("utf-8")
        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="توکن داشبورد نادرست است.")

    # ---------------------------------------------------------------- میان‌افزارها
    @app.middleware("http")
    async def security_and_limits(request: Request, call_next):
        """سقف حجم بدنه + هدرهای امنیتی + ممنوعیت کش پاسخ‌های API."""
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_REQUEST_BYTES:
                    return _with_security_headers(
                        JSONResponse(status_code=413, content={"detail": "حجم درخواست زیاد است."})
                    )
            except ValueError:
                return _with_security_headers(
                    JSONResponse(status_code=400, content={"detail": "هدر Content-Length نامعتبر."})
                )
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return _with_security_headers(response)

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        """خطای پیش‌بینی‌نشده: جزئیات در لاگ، پاسخ عمومی به کاربر."""
        log.exception(
            "خطای پیش‌بینی‌نشده در درخواست %s %s: %s", request.method, request.url.path, exc
        )
        return _with_security_headers(
            JSONResponse(status_code=500, content={"detail": "خطای داخلی سرور."})
        )

    # فایل‌های استاتیک داشبورد (JS/CSS جدا از HTML برای CSP سخت‌گیرانه‌تر و کش بهتر)
    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    # ---------------------------------------------------------------- ابزارهای ورودی
    async def _read_body(request: Request, limit: int) -> bytes:
        """خواندن بدنه با سقف بایت (حتی وقتی Content-Length نیست یا دروغ است)."""
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise HTTPException(status_code=413, detail="حجم درخواست زیاد است.")
            body.extend(chunk)
        return bytes(body)

    async def _json_object(request: Request, *, allow_empty: bool = False) -> dict[str, Any]:
        """خواندن بدنهٔ JSON به‌صورت شیء؛ خطای قالب/نوع با کد ۴۰۰ برمی‌گردد."""
        raw = await _read_body(request, MAX_JSON_BYTES)
        if not raw:
            if allow_empty:
                return {}
            raise HTTPException(status_code=400, detail="بدنهٔ درخواست خالی است.")
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(status_code=400, detail="بدنهٔ JSON نامعتبر.") from None
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="بدنهٔ JSON باید یک شیء باشد.")
        return payload

    def _text_field(
        payload: dict[str, Any],
        key: str,
        *,
        label: str,
        max_length: int,
        required: bool = True,
        default: str = "",
    ) -> str:
        """خواندن فیلد متنی و اعتبارسنجی نوع و طول؛ خطا همیشه کد ۴۰۰ دارد."""
        value = payload.get(key, default)
        if value is None:
            value = default
        if not isinstance(value, str):
            raise HTTPException(status_code=400, detail=f"{label} باید متن باشد.")
        cleaned = value.strip()
        if required and not cleaned:
            raise HTTPException(status_code=400, detail=f"{label} خالی است.")
        if len(cleaned) > max_length:
            raise HTTPException(
                status_code=400, detail=f"{label} نباید بیش از {max_length} کاراکتر باشد."
            )
        return cleaned

    # ---------------------------------------------------------------- صفحهٔ اصلی و سلامت
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        html_path = WEB_DIR / "index.html"
        if not html_path.exists():
            return "<h1>web/index.html پیدا نشد</h1>"
        return html_path.read_text(encoding="utf-8")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        """پاسخ به درخواست خودکار مرورگرها برای favicon.ico."""
        return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        """بررسی زنده‌بودن سرویس برای مانیتورینگ/اورکستریشن (بدون نیاز به توکن)."""
        return {
            "status": "ok",
            "version": __version__,
            "uptime_seconds": round(time.time() - app.state.started_at, 1),
        }

    # ---------------------------------------------------------------- وضعیت
    @app.get("/api/status", dependencies=[Depends(check_token)])
    async def status() -> dict[str, Any]:
        host = settings.ollama_host
        cached_at, cached_ok = app.state.ollama_cache
        if time.time() - cached_at > OLLAMA_PROBE_CACHE_SECONDS:
            # قفل از هجوم هم‌زمان چند درخواست به اولاما جلوگیری می‌کند
            async with app.state.ollama_probe_lock:
                cached_at, cached_ok = app.state.ollama_cache
                if time.time() - cached_at > OLLAMA_PROBE_CACHE_SECONDS:
                    cached_ok = await _probe_ollama(host)
                    app.state.ollama_cache = (time.time(), cached_ok)
        persona = get_persona(memory.get_or_create_session(WEB_CHAT_ID).persona_id)
        stats = memory.get_stats(WEB_CHAT_ID)
        return {
            "model": memory.get_model(WEB_CHAT_ID, settings.model_name),
            "vision_model": settings.vision_model,
            "ollama_ok": cached_ok,
            "demo_mode": cached_ok is False,
            "persona": {"id": persona.id, "name": persona.name, "icon": persona.icon},
            "stats": stats,
            "uptime_seconds": round(time.time() - app.state.started_at, 1),
            "max_facts": MAX_FACTS_PER_SESSION,
        }

    # ---------------------------------------------------------------- شخصیت‌ها
    @app.get("/api/personas", dependencies=[Depends(check_token)])
    def personas() -> list[dict[str, str]]:
        return [
            {"id": p.id, "name": p.name, "icon": p.icon, "description": p.description}
            for p in list_personas()
        ]

    @app.post("/api/persona", dependencies=[Depends(check_token)])
    async def set_persona(request: Request) -> dict[str, str]:
        payload = await _json_object(request)
        persona_id = _text_field(payload, "persona_id", label="شخصیت", max_length=64)
        if persona_id not in PERSONAS:
            raise HTTPException(status_code=400, detail="شخصیت ناشناخته است.")
        memory.set_persona(WEB_CHAT_ID, persona_id)
        persona = get_persona(persona_id)
        return {"id": persona.id, "name": persona.name, "icon": persona.icon}

    # ---------------------------------------------------------------- تاریخچه و نشست
    @app.get("/api/history", dependencies=[Depends(check_token)])
    def history() -> list[dict[str, str]]:
        return [
            {"role": m.role, "content": m.content, "timestamp": m.timestamp}
            for m in memory.get_history(WEB_CHAT_ID)
        ]

    @app.get("/api/sessions", dependencies=[Depends(check_token)])
    def sessions() -> list[dict[str, Any]]:
        return memory.list_sessions()

    @app.post("/api/clear", dependencies=[Depends(check_token)])
    def clear() -> dict[str, Any]:
        memory.clear(WEB_CHAT_ID)
        return {"ok": True, "facts_kept": memory.get_facts(WEB_CHAT_ID)}

    # ---------------------------------------------------------------- حافظهٔ ماندگار
    @app.post("/api/facts", dependencies=[Depends(check_token)])
    async def add_fact(request: Request) -> dict[str, Any]:
        payload = await _json_object(request)
        fact = _text_field(payload, "fact", label="واقعیت", max_length=MAX_FACT_CHARS)
        status = memory.add_fact(WEB_CHAT_ID, fact)
        if status == "full":
            raise HTTPException(
                status_code=409,
                detail=f"سقف {MAX_FACTS_PER_SESSION} واقعیت ماندگار پر است.",
            )
        return {"status": status, "facts": memory.get_facts(WEB_CHAT_ID)}

    @app.delete("/api/facts/{key}", dependencies=[Depends(check_token)])
    def delete_fact(key: str) -> dict[str, Any]:
        if len(key) > 500:
            raise HTTPException(status_code=400, detail="کلید واقعیت بیش از حد طولانی است.")
        removed = memory.forget_fact(WEB_CHAT_ID, key)
        if removed is None:
            raise HTTPException(status_code=404, detail="در حافظه پیدا نشد.")
        return {"removed": removed, "facts": memory.get_facts(WEB_CHAT_ID)}

    # ---------------------------------------------------------------- حالت مزاج
    @app.get("/api/moods", dependencies=[Depends(check_token)])
    def moods() -> dict[str, Any]:
        current = get_mood(memory.get_mood(WEB_CHAT_ID))
        return {
            "current": {"id": current.id, "name": current.name, "icon": current.icon},
            "available": [
                {"id": m.id, "name": m.name, "icon": m.icon, "description": m.description}
                for m in list_moods()
            ],
        }

    @app.post("/api/mood", dependencies=[Depends(check_token)])
    async def set_mood(request: Request) -> dict[str, str]:
        payload = await _json_object(request)
        mood_id = _text_field(payload, "mood_id", label="مزاج", max_length=64)
        if mood_id == "random":
            current = get_mood(memory.get_mood(WEB_CHAT_ID))
            resolved = random_mood(exclude=None if current.id == "none" else current.id)
            mood_id = resolved.id
        elif mood_id not in {m.id for m in list_moods()} | {"none"}:
            raise HTTPException(status_code=400, detail="مزاج ناشناخته است.")
        memory.set_mood(WEB_CHAT_ID, mood_id)
        mood = get_mood(mood_id)
        return {"id": mood.id, "name": mood.name, "icon": mood.icon}

    # ---------------------------------------------------------------- مسابقهٔ دانش
    @app.get("/api/quiz", dependencies=[Depends(check_token)])
    def quiz_info() -> dict[str, Any]:
        """جدول امتیاز و بانک پرسش برای نمایش در داشبورد."""
        quiz = quiz_engine()
        return {
            "categories": [
                {"id": c.id, "name": c.name, "icon": c.icon, "count": quiz.question_count(c.id)}
                for c in QUIZ_CATEGORIES.values()
            ],
            "total_questions": quiz.question_count(),
            "round_seconds": quiz.round_seconds,
            "questions_per_match": quiz.questions_per_match,
            # جدول کل: داشبورد نمای کلی همهٔ چت‌ها را نشان می‌دهد
            "leaderboard": quiz.leaderboard(WEB_CHAT_ID, limit=10),
            "global_leaderboard": quiz.global_leaderboard(limit=10),
        }

    @app.post("/api/quiz/reset", dependencies=[Depends(check_token)])
    def quiz_reset() -> dict[str, int]:
        """پاک‌کردن امتیازهای همین چت وب از جدول."""
        removed = quiz_engine().reset_scores(WEB_CHAT_ID)
        return {"removed": removed}

    # ---------------------------------------------------------------- پایگاه دانش (RAG)
    @app.get("/api/knowledge", dependencies=[Depends(check_token)])
    def knowledge_list() -> dict[str, Any]:
        kb = knowledge.get(WEB_CHAT_ID)
        return {"chunks": len(kb), "max_chunks": kb.max_chunks, "sources": kb.sources}

    @app.post("/api/knowledge", dependencies=[Depends(check_token)])
    async def knowledge_add(request: Request) -> dict[str, Any]:
        payload = await _json_object(request)
        text = _text_field(payload, "text", label="متن", max_length=MAX_KNOWLEDGE_TEXT_CHARS)
        source = (
            _text_field(
                payload,
                "source",
                label="نام سند",
                max_length=MAX_SOURCE_CHARS,
                required=False,
                default="",
            )
            or "web-input"
        )
        kb = knowledge.get(WEB_CHAT_ID)
        added = kb.add_text(text, source)
        return {"added": added, "chunks": len(kb), "sources": kb.sources}

    @app.delete("/api/knowledge", dependencies=[Depends(check_token)])
    async def knowledge_clear(request: Request) -> dict[str, Any]:
        payload = await _json_object(request, allow_empty=True)
        source = payload.get("source")
        if source is not None and not isinstance(source, str):
            raise HTTPException(status_code=400, detail="نام سند باید متن باشد.")
        source = source.strip() if isinstance(source, str) else ""
        kb = knowledge.get(WEB_CHAT_ID)
        removed = kb.clear(source or None)
        return {"removed": removed, "chunks": len(kb)}

    @app.post("/api/knowledge/search", dependencies=[Depends(check_token)])
    async def knowledge_search(request: Request) -> dict[str, Any]:
        payload = await _json_object(request)
        query = _text_field(payload, "query", label="پرسش", max_length=MAX_QUERY_CHARS)
        raw_k = payload.get("k")
        if raw_k in (None, ""):
            k = settings.rag_top_k
        else:
            try:
                k = int(raw_k)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="مقدار k باید عدد باشد.") from None
            if not MIN_SEARCH_K <= k <= MAX_SEARCH_K:
                raise HTTPException(
                    status_code=400,
                    detail=f"مقدار k باید بین {MIN_SEARCH_K} و {MAX_SEARCH_K} باشد.",
                )
        kb = knowledge.get(WEB_CHAT_ID)
        hits = kb.search(query, k=k)
        return {
            "results": [{"source": c.source, "score": round(s, 4), "text": c.text} for c, s in hits]
        }

    # ---------------------------------------------------------------- صدا (TTS/STT)
    @app.post("/api/tts", dependencies=[Depends(check_token)])
    async def tts(request: Request) -> Response:
        payload = await _json_object(request)
        text = _text_field(payload, "text", label="متن", max_length=MAX_TTS_CHARS)
        try:
            audio_bytes = await synthesize_speech(
                text=text,
                voice=settings.tts_voice,
            )
        except AudioError as exc:
            raise HTTPException(status_code=424, detail=str(exc)) from exc
        except Exception as exc:
            log.warning("TTS وب ناموفق: %s", exc)
            raise HTTPException(status_code=502, detail="ساخت گفتار ناموفق بود.") from exc
        return Response(content=audio_bytes, media_type="audio/ogg")

    @app.post("/api/stt", dependencies=[Depends(check_token)])
    async def stt(request: Request) -> dict[str, str]:
        # بدنهٔ خام = خود فایل صوتی
        audio_bytes = await _read_body(request, MAX_STT_BYTES)
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="بدنهٔ صوتی خالی است.")
        try:
            text = await transcribe_audio(
                audio_bytes=audio_bytes,
                model=settings.stt_model,
            )
        except AudioError as exc:
            raise HTTPException(status_code=424, detail=str(exc)) from exc
        except Exception as exc:
            log.warning("STT وب ناموفق: %s", exc)
            raise HTTPException(status_code=502, detail="تبدیل گفتار ناموفق بود.") from exc
        return {"text": text}

    # ---------------------------------------------------------------- خروجی Markdown
    @app.get("/api/export", dependencies=[Depends(check_token)])
    def export() -> Response:
        session = memory.get_or_create_session(WEB_CHAT_ID)
        lines = ["# خروجی گفتگوی IRCbot (داشبورد وب)", ""]
        if session.facts:
            lines.append("## واقعیت‌های ماندگار")
            lines.extend(f"- {fact}" for fact in session.facts)
            lines.append("")
        lines.append("## گفتگو")
        for m in memory.get_history(WEB_CHAT_ID):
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
        payload = await _json_object(request)
        message = _text_field(payload, "message", label="پیام", max_length=8000)

        memory.add_user_message(WEB_CHAT_ID, message)
        messages = memory.get_messages_for_llm(WEB_CHAT_ID)
        # RAG: جست‌وجوی خودکار در پایگاه دانش و الصاق زمینه به پرامپت
        # (بدون آلوده‌کردن تاریخچهٔ ماندگار پیام‌ها)
        if settings.rag_enabled:
            kb = knowledge.get(WEB_CHAT_ID)
            if len(kb) > 0:
                rag_context = kb.format_context(message, k=settings.rag_top_k)
                if rag_context:
                    messages.insert(1, {"role": "system", "content": rag_context})
        model = memory.get_model(WEB_CHAT_ID, settings.model_name)

        async def _maybe_summarize() -> None:
            """خلاصه‌سازی خودکار تاریخچهٔ بلند؛ خطاها بی‌صدا نادیده گرفته می‌شوند."""
            if not settings.auto_summarize:
                return
            try:

                async def _llm(transcript: str) -> str:
                    return await llm_summarize_with(
                        transcript,
                        host=settings.ollama_host,
                        model=memory.get_model(WEB_CHAT_ID, settings.model_name),
                        timeout=settings.llm_timeout,
                    )

                await summarize_conversation(
                    memory,
                    WEB_CHAT_ID,
                    threshold=settings.summarize_threshold,
                    keep_recent=settings.summarize_keep_recent,
                    llm_summarize=_llm,
                )
            except Exception as exc:
                log.debug("خلاصه‌سازی خودکار وب ممکن نبود: %s", exc)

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
                    meta=meta,
                ):
                    received.append(delta)
                    yield _sse({"type": "delta", "text": delta})
                answer = "".join(received).strip() or "پاسخی از مدل دریافت نشد."
                memory.add_assistant_message(WEB_CHAT_ID, answer)
                elapsed = time.monotonic() - started
                tokens_per_sec = _tokens_per_sec(meta, elapsed)
                yield _sse({"type": "done", "demo": False, "tokens_per_sec": tokens_per_sec})
                await _maybe_summarize()
            except Exception as exc:
                if received:
                    # پاسخ نیمه‌کاره را نگه دار و خطا را جدا اعلام کن
                    memory.add_assistant_message(WEB_CHAT_ID, "".join(received))
                    log.warning("خطای جریان وب پس از %d تکه: %s", len(received), exc)
                    # متن خطای LLM فارسی و آمادهٔ نمایش است؛ خطای ناشناخته جزئیاتش افشا نمی‌شود
                    detail = (
                        str(exc)
                        if isinstance(exc, LLMError)
                        else "خطا در ادامهٔ پاسخ؛ دوباره تلاش کنید."
                    )
                    yield _sse({"type": "error", "text": detail})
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
                await _maybe_summarize()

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
