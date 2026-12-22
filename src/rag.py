"""پایگاه دانش RAG — ایندکس و جست‌وجوی معنایی اسناد، بدون هیچ وابستگی خارجی.

پیاده‌سازی TF-IDF + شباهت کسینوس با توکنایزِ سازگار با فارسی. چون کاملاً محلی
و قطعی است، بدون نیاز به مدل امبدینگ یا سرویس شبکه کار می‌کند و به‌راحتی تست
می‌شود. (در آینده می‌توان لایهٔ امبدینگ Ollama/OpenAI را به‌عنوان بهبود افزود.)

جریان کاری:
    kb = KnowledgeBase()
    kb.add_text(matn, "نام-فایل")      # قطعه‌بندی و ایندکس
    hits = kb.search("پرسش", k=3)      # بازیابیِ بهترین قطعه‌ها
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

log = logging.getLogger("bot.rag")

# نگاشت حروف عربیِ رایج به معادل فارسی برای یکدست‌سازی توکنایز
_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "ي": "ی",  # ی
        "ى": "ی",  # ى
        "ك": "ک",  # ک
        "ة": "ه",  # ة
        "‌": "‌",  # ZWNJ (بی‌تغییر)
    }
)

# واژه‌های پرکاربرد فارسی/انگلیسی که سیگنال معنایی ندارند
STOPWORDS = frozenset(
    {
        "و",
        "در",
        "به",
        "از",
        "که",
        "این",
        "آن",
        "با",
        "را",
        "است",
        "برای",
        "یا",
        "تا",
        "هم",
        "ای",
        "اینجا",
        "چون",
        "هیچ",
        "چگونه",
        "چی",
        "چه",
        "ها",
        "می",
        "نی",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "you",
        "not",
        "but",
        "have",
        "has",
        "had",
        "they",
        "their",
        "about",
    }
)

# پسوند جمعِ رایج فارسی برای ریشه‌یابی سبک (کانتینرها → کانتینر)
_PLURAL_SUFFIXES = ("هایی", "ها")


def _light_stem(token: str) -> str:
    """حذف پسوند جمعِ فارسی، فقط اگر ریشهٔ معناداری باقی بماند."""
    for suffix in _PLURAL_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)]
    return token


# الگوی توکن: رشته‌ای از حروف (فارسی/عربی/لاتین) بدون رقم و زیرخط
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def normalize(text: str) -> str:
    """یکدست‌سازی حروف عربی→فارسی و یکسان‌سازی فاصله‌های جداکننده."""
    return text.translate(_ARABIC_TO_PERSIAN)


def tokenize(text: str) -> list[str]:
    """توکنایز به واژه‌های معنادار (حروف، بدون stopwords و تک‌حروفی‌ها) با ریشه‌یابی جمع."""
    normalized = normalize(text.lower())
    tokens = _TOKEN_RE.findall(normalized)
    return [_light_stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS]


@dataclass
class Chunk:
    text: str
    source: str
    index: int
    # بردار TF-IDF و هنجار آن (پس از ایندکس پر می‌شوند)
    _vector: dict[str, float] = field(default_factory=dict, repr=False)
    _norm: float = 0.0


class KnowledgeBase:
    """مخزن اسنادِ یک چت با جست‌وجوی TF-IDF کسینوسی."""

    def __init__(self, chunk_size: int = 1200, max_chunks: int = 2000):
        self.chunk_size = max(200, chunk_size)
        self.max_chunks = max(1, max_chunks)
        self._chunks: list[Chunk] = []
        self._dirty = True  # نیاز به بازسازی ایندکس TF-IDF
        self._idf: dict[str, float] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------ ایندکس‌گذاری
    def add_text(self, text: str, source: str = "document") -> int:
        """قطعه‌بندی متن و افزودن به پایگاه؛ تعداد قطعه‌های افزوده‌شده."""
        text = text.strip()
        if not text:
            return 0
        pieces = self._chunk_text(text)
        with self._lock:
            remaining = self.max_chunks - len(self._chunks)
            if remaining <= 0:
                log.warning(
                    "سقف %d قطعهٔ پایگاه دانش پر است؛ «%s» ایندکس نشد.", self.max_chunks, source
                )
                return 0
            if len(pieces) > remaining:
                log.warning(
                    "«%s» به %d قطعه کاهش یافت تا سقف %d قطعه‌ای پایگاه دانش رعایت شود.",
                    source,
                    remaining,
                    self.max_chunks,
                )
                pieces = pieces[:remaining]
            start = len(self._chunks)
            for offset, piece in enumerate(pieces):
                self._chunks.append(Chunk(text=piece, source=source, index=start + offset))
            self._dirty = True
            log.info(
                "«%s» با %d قطعه ایندکس شد (مجموع: %d).", source, len(pieces), len(self._chunks)
            )
            return len(pieces)

    def _chunk_text(self, text: str) -> list[str]:
        """شکستن متن به قطعه‌های حداکثر chunk_size کاراکتری روی مرز بند/جمله."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks: list[str] = []
        current = ""
        for para in paragraphs:
            # بندِ بزرگ‌تر از سقف را با برش سخت تکه کن
            while len(para) > self.chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(para[: self.chunk_size])
                para = para[self.chunk_size :]
            if not para:
                continue
            if len(current) + len(para) + 1 <= self.chunk_size:
                current = f"{current}\n\n{para}" if current else para
            else:
                if current:
                    chunks.append(current)
                current = para
        if current:
            chunks.append(current)
        return chunks

    def clear(self, source: str | None = None) -> int:
        """پاک‌کردن همه یا یک منبع؛ تعداد قطعه‌های حذف‌شده."""
        with self._lock:
            if source is None:
                removed = len(self._chunks)
                self._chunks.clear()
                self._idf.clear()
            else:
                before = len(self._chunks)
                self._chunks = [c for c in self._chunks if c.source != source]
                removed = before - len(self._chunks)
            self._dirty = True
            return removed

    @property
    def sources(self) -> list[str]:
        """فهرست یکتای منابع ایندکس‌شده."""
        with self._lock:
            seen: dict[str, int] = {}
            for c in self._chunks:
                seen[c.source] = seen.get(c.source, 0) + 1
            return [f"{src} ({n} قطعه)" for src, n in seen.items()]

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks)

    # ------------------------------------------------------------ جست‌وجو
    def _build_index(self) -> None:
        """ساخت بردارهای TF-IDF و هنجارها برای همهٔ قطعه‌ها."""
        n = len(self._chunks)
        if n == 0:
            self._idf = {}
            self._dirty = False
            return
        # فرکانس سند هر توکن (چند قطعه آن را دارند) برای IDF
        doc_freq: Counter[str] = Counter()
        token_counts: list[Counter[str]] = []
        for chunk in self._chunks:
            counts = Counter(tokenize(chunk.text))
            token_counts.append(counts)
            doc_freq.update(counts.keys())
        # IDF نرم‌شده
        idf = {tok: math.log((1 + n) / (1 + df)) + 1 for tok, df in doc_freq.items()}
        self._idf = idf
        for chunk, counts in zip(self._chunks, token_counts, strict=True):
            vector: dict[str, float] = {}
            for tok, tf in counts.items():
                # مقیاس‌گذاری زیرخطی TF + وزن IDF
                vector[tok] = (1 + math.log(tf)) * idf.get(tok, 1.0)
            chunk._vector = vector
            chunk._norm = math.sqrt(sum(w * w for w in vector.values())) or 1.0
        self._dirty = False

    def search(self, query: str, k: int = 3, min_score: float = 0.01) -> list[tuple[Chunk, float]]:
        """بازیابیِ k قطعهٔ برتر بر اساس شباهت کسینوسی با پرسش."""
        if not query.strip():
            return []
        with self._lock:
            if not self._chunks:
                return []
            if self._dirty:
                self._build_index()
            q_counts = Counter(tokenize(query))
            # پرسش هم با همان وزن IDF سند وزن‌دهی می‌شود تا شباهت کسینوسی متقارن و درست باشد
            q_vector = {
                tok: (1 + math.log(tf)) * self._idf.get(tok, 1.0) for tok, tf in q_counts.items()
            }
            q_norm = math.sqrt(sum(w * w for w in q_vector.values())) or 1.0

            scored: list[tuple[Chunk, float]] = []
            for chunk in self._chunks:
                dot = sum(w * chunk._vector.get(tok, 0.0) for tok, w in q_vector.items())
                if dot <= 0:
                    continue
                score = dot / (q_norm * chunk._norm)
                if score >= min_score:
                    scored.append((chunk, score))
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[:k]

    def format_context(self, query: str, k: int = 3) -> str:
        """ساخت بلوک زمینهٔ آمادهٔ الصاق به پرامپت از نتایج جست‌وجو."""
        hits = self.search(query, k=k)
        if not hits:
            return ""
        lines = ["زمینهٔ بازیابی‌شده از پایگاه دانش (در صورتِ مربوط بودن به پرسش استفاده کن):"]
        for i, (chunk, score) in enumerate(hits, 1):
            lines.append(f"\n[منبع {i}: {chunk.source} —شباهت {score:.2f}]\n{chunk.text}")
        return "\n".join(lines)


class KnowledgeStore:
    """نگاشت chat_id → KnowledgeBase برای جداکردن دانش هر گفتگو."""

    def __init__(self, chunk_size: int = 1200, max_chunks: int = 2000):
        self.chunk_size = chunk_size
        self.max_chunks = max_chunks
        self._kbs: dict[int, KnowledgeBase] = {}
        self._lock = threading.RLock()

    def get(self, chat_id: int) -> KnowledgeBase:
        with self._lock:
            if chat_id not in self._kbs:
                self._kbs[chat_id] = KnowledgeBase(
                    chunk_size=self.chunk_size, max_chunks=self.max_chunks
                )
            return self._kbs[chat_id]

    def clear(self, chat_id: int) -> None:
        with self._lock:
            self._kbs.pop(chat_id, None)

    def known_chats(self) -> list[int]:
        with self._lock:
            items = list(self._kbs.items())
        return [cid for cid, kb in items if len(kb) > 0]
