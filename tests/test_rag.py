"""تست‌های ماژول پایگاه دانش RAG."""

from src.rag import KnowledgeBase, KnowledgeStore, normalize, tokenize


def test_tokenize_handles_persian_and_zwnj():
    tokens = tokenize("زبانِ برنامه‌نویسی پایتون")
    assert "برنامه" in tokens or "برنامه‌نویسی" in tokens
    assert "پایتون" in tokens


def test_normalize_maps_arabic_letters():
    assert normalize("كلمة") == normalize("کلمه")


def test_tokenize_drops_stopwords_and_short():
    tokens = tokenize("و در به من هو")
    assert "و" not in tokens
    assert "در" not in tokens
    assert "به" not in tokens


def test_light_stem_matches_plural_to_singular():
    # «کانتینرها» باید با پرسش «کانتینر» تطبیق یابد
    assert "کانتینر" in tokenize("کانتینرها")
    assert "کتاب" in tokenize("کتاب‌ها")
    # واژه‌ای که «ها» بخشی از ریشه‌اش است دست‌نخورده می‌ماند
    assert "بها" in tokenize("بها")


def test_search_survives_plural_mismatch():
    kb = KnowledgeBase(chunk_size=400)
    kb.add_text("داکر کانتینرها را مدیریت می‌کند.", "داکر")
    hits = kb.search("کانتینر", k=1)
    assert hits and hits[0][0].source == "داکر"


def test_add_text_chunks_and_counts():
    kb = KnowledgeBase(chunk_size=200)
    long_text = "پاراگراف بلند دربارهٔ پایتون. " * 40
    added = kb.add_text(long_text, "جزوه")
    assert added >= 2
    assert len(kb) == added
    assert all(c.source == "جزوه" for c in kb._chunks)


def test_search_ranks_relevant_chunk_first():
    kb = KnowledgeBase(chunk_size=500)
    kb.add_text("پایتون برای علم داده و هوش مصنوعی عالی است.", "درباره-پایتون")
    kb.add_text("داکر کانتینرها را مدیریت می‌کند و compose چند سرویس را بالا می‌آورد.", "درباره-داکر")

    hits = kb.search("هوش مصنوعی و علم داده", k=2)
    assert hits, "باید نتیجه برگرداند"
    assert hits[0][0].source == "درباره-پایتون"
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_irrelevant_query_returns_nothing():
    kb = KnowledgeBase()
    kb.add_text("تاریخ جنگ‌های جهانی اول و دوم.", "تاریخ")
    hits = kb.search("فرمول مشتق Functions", k=3, min_score=0.2)
    assert hits == [] or all(score < 0.2 for _, score in hits)


def test_empty_kb_search_is_safe():
    kb = KnowledgeBase()
    assert kb.search("هر چیزی") == []
    assert kb.format_context("چیزی") == ""


def test_clear_single_source_and_all():
    kb = KnowledgeBase()
    kb.add_text("متن اول.", "منبع-الف")
    kb.add_text("متن دوم.", "منبع-ب")
    removed = kb.clear("منبع-الف")
    assert removed == 1
    assert len(kb) == 1
    assert kb.clear() == 1
    assert len(kb) == 0


def test_sources_lists_unique_with_counts():
    kb = KnowledgeBase(chunk_size=150)
    kb.add_text("جملهٔ اول." * 30, "یک")
    kb.add_text("جملهٔ دوم.", "دو")
    sources = kb.sources
    assert any(s.startswith("یک (") for s in sources)
    assert any(s.startswith("دو (") for s in sources)


def test_format_context_includes_sources_and_text():
    kb = KnowledgeBase(chunk_size=400)
    kb.add_text("راهنمای کامل داکر: کانتینر، ایمیج و ولوم.", "داکر-راهنما")
    context = kb.format_context("داکر چیست؟", k=1)
    assert "داکر-راهنما" in context
    assert "کانتینر" in context
    assert "بازیابی" in context


def test_empty_text_add_is_noop():
    kb = KnowledgeBase()
    assert kb.add_text("   ", "خالی") == 0
    assert len(kb) == 0


def test_store_isolates_chats():
    store = KnowledgeStore(chunk_size=300)
    kb_a = store.get(111)
    kb_b = store.get(222)
    kb_a.add_text("دانش چت الف.", "سند")
    assert len(kb_b) == 0
    assert store.get(111) is kb_a  # همان نمونهٔ کش‌شده
    assert store.known_chats() == [111]
    store.clear(111)
    assert store.known_chats() == []


def test_reindex_after_new_documents():
    kb = KnowledgeBase(chunk_size=400)
    kb.add_text("گربه‌ها حیوان خانگی محبوبی هستند.", "حیوانات")
    first = kb.search("گربه", k=1)
    assert first
    kb.add_text("پنگوئن‌ها هم حیوان جالبی هستند.", "حیوانات")
    second = kb.search("پنگوئن", k=1)
    assert second and second[0][0].source == "حیوانات"


def test_max_chunks_caps_index_size():
    kb = KnowledgeBase(chunk_size=200, max_chunks=2)
    long_text = "پاراگراف بلند دربارهٔ پایتون. " * 40
    assert kb.add_text(long_text, "جزوه") == 2
    assert len(kb) == 2
    assert kb.add_text("متن تازه‌تر.", "دیگر") == 0
