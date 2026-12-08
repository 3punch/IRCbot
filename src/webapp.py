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

from src.audio import AudioError, synthesize_speech, transcribe_audio
from src.config import Settings
from src.llm import stream_generate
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
    # پایگاه دانش RAG چت وب (ایندکس متن + جست‌وجوی TF-IDF محلی)
    knowledge = KnowledgeStore(chunk_size=settings.rag_chunk_size)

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

    # ---------------------------------------------------------------- حالت مزاج
    @app.get("/api/moods", dependencies=[Depends(check_token)])
    def moods() -> dict:
        current = get_mood(memory.get_mood(WEB_CHAT_ID))
        return {
            "current": {"id": current.id, "name": current.name, "icon": current.icon},
            "available": [
                {"id": m.id, "name": m.name, "icon": m.icon, "description": m.description}
                for m in list_moods()
            ],
        }

    @app.post("/api/mood", dependencies=[Depends(check_token)])
    async def set_mood(request: Request) -> dict:
        payload = await request.json()
        mood_id = str(payload.get("mood_id") or "")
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
    def quiz_info() -> dict:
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
    def quiz_reset() -> dict:
        """پاک‌کردن امتیازهای همین چت وب از جدول."""
        removed = quiz_engine().reset_scores(WEB_CHAT_ID)
        return {"removed": removed}

    # ---------------------------------------------------------------- پایگاه دانش (RAG)
    @app.get("/api/knowledge", dependencies=[Depends(check_token)])
    def knowledge_list() -> dict:
        kb = knowledge.get(WEB_CHAT_ID)
        return {"chunks": len(kb), "sources": kb.sources}

    @app.post("/api/knowledge", dependencies=[Depends(check_token)])
    async def knowledge_add(request: Request) -> dict:
        payload = await request.json()
        text = str(payload.get("text") or "").strip()
        source = str(payload.get("source") or "").strip() or "web-input"
        if not text:
            raise HTTPException(status_code=400, detail="متن خالی است.")
        kb = knowledge.get(WEB_CHAT_ID)
        added = kb.add_text(text, source)
        return {"added": added, "chunks": len(kb), "sources": kb.sources}

    @app.delete("/api/knowledge", dependencies=[Depends(check_token)])
    async def knowledge_clear(request: Request) -> dict:
        payload = {}
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        source = payload.get("source")
        kb = knowledge.get(WEB_CHAT_ID)
        removed = kb.clear(source if isinstance(source, str) and source else None)
        return {"removed": removed, "chunks": len(kb)}

    @app.post("/api/knowledge/search", dependencies=[Depends(check_token)])
    async def knowledge_search(request: Request) -> dict:
        payload = await request.json()
        query = str(payload.get("query") or "").strip()
        k = int(payload.get("k") or settings.rag_top_k)
        if not query:
            raise HTTPException(status_code=400, detail="پرسش خالی است.")
        kb = knowledge.get(WEB_CHAT_ID)
        hits = kb.search(query, k=k)
        return {
            "results": [{"source": c.source, "score": round(s, 4), "text": c.text} for c, s in hits]
        }

    # ---------------------------------------------------------------- صدا (TTS/STT)
    @app.post("/api/tts", dependencies=[Depends(check_token)])
    async def tts(request: Request) -> Response:
        payload = await request.json()
        text = str(payload.get("text") or "").strip()
        try:
            audio_bytes = await synthesize_speech(
                api_key=settings.api_key,
                api_base_url=settings.api_base_url,
                text=text,
                voice=settings.tts_voice,
                model=settings.tts_model,
            )
        except AudioError as exc:
            raise HTTPException(status_code=424, detail=str(exc)) from exc
        except Exception as exc:
            log.warning("TTS وب ناموفق: %s", exc)
            raise HTTPException(status_code=502, detail="ساخت گفتار ناموفق بود.") from exc
        return Response(content=audio_bytes, media_type="audio/mpeg")

    @app.post("/api/stt", dependencies=[Depends(check_token)])
    async def stt(request: Request) -> dict:
        # بدنهٔ خام = خود فایل صوتی؛ نام فایل با کوئری filename می‌آید
        audio_bytes = await request.body()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="بدنهٔ صوتی خالی است.")
        filename = request.query_params.get("filename") or "voice.webm"
        try:
            text = await transcribe_audio(
                api_key=settings.api_key,
                api_base_url=settings.api_base_url,
                audio_bytes=audio_bytes,
                filename=filename,
                model=settings.stt_model,
            )
        except AudioError as exc:
            raise HTTPException(status_code=424, detail=str(exc)) from exc
        except Exception as exc:
            log.warning("STT وب ناموفق: %s", exc)
            raise HTTPException(status_code=502, detail="تبدیل گفتار ناموفق بود.") from exc
        return {"text": text}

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
        # RAG: جست‌وجوی خودکار در پایگاه دانش و الصاق زمینه به پرامپت
        # (بدون آلوده‌کردن تاریخچهٔ ماندگار پیام‌ها)
        rag_context = ""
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
                        api_key=settings.api_key,
                        api_base_url=settings.api_base_url,
                        api_model=settings.api_model,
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
                await _maybe_summarize()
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
