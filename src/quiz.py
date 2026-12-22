"""موتور مسابقهٔ دانش (Quiz) — بانک پرسش فارسی، دور بازی زنده و جدول امتیاز ماندگار.

طراحی این ماژول عمداً کاملاً همگام (sync) و بدون وابستگی به شبکه یا گیت‌های
bash است تا:

* بدون هیچ مدل زبانی و حتی بدون اینترنت کار کند (پرسش‌ها از بانک داخلی می‌آیند)،
* در تست‌ها با ساعت و تولیدکنندهٔ تصادفیِ تزریقی کاملاً قطعی باشد،
* لایهٔ تلگرام تنها مسئول نمایش و تایمر باشد، نه منطق بازی.

جریان معمول::

    engine = QuizEngine(state_dir=".state", round_seconds=30)
    rnd = engine.start_match(chat_id, category="science")
    outcome = engine.answer(chat_id, user_id, "علی", option_index=2)
    if outcome.kind == "correct":
        ...
    nxt = engine.next_question(chat_id)   # None یعنی مسابقه تمام شد
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("bot.quiz")

# نگاشت ارقام لاتین به فارسی؛ متن‌های مسابقه در تلگرام و IRC با آن زیبا می‌شوند
_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def to_persian_digits(value: object) -> str:
    """نمایش عدد با ارقام فارسی برای متن‌های کاربرپسند مسابقه."""
    return str(value).translate(_PERSIAN_DIGITS)


# ───────────────────────────────── دسته‌ها ─────────────────────────────────


@dataclass(frozen=True)
class QuizCategory:
    """یک دستهٔ موضوعی مسابقه."""

    id: str
    name: str
    icon: str


QUIZ_CATEGORIES: dict[str, QuizCategory] = {
    "science": QuizCategory("science", "دانش و علم", "🔬"),
    "history": QuizCategory("history", "تاریخ", "🏛"),
    "geography": QuizCategory("geography", "جغرافیا", "🌍"),
    "literature": QuizCategory("literature", "ادبیات", "📚"),
    "technology": QuizCategory("technology", "فناوری", "💻"),
}

# نام‌های جایگزین (فارسی و انگلیسی) برای انتخاب دسته در /quiz
CATEGORY_ALIASES: dict[str, str] = {
    "science": "science",
    "علم": "science",
    "علوم": "science",
    "دانش": "science",
    "history": "history",
    "تاریخ": "history",
    "geography": "geography",
    "جغرافیا": "geography",
    "جغرافی": "geography",
    "literature": "literature",
    "ادبیات": "literature",
    "technology": "technology",
    "فناوری": "technology",
    "تکنولوژی": "technology",
}


def normalize_category(raw: str) -> str | None:
    """تبدیل ورودی کاربر (فارسی/انگلیسی) به شناسهٔ دسته؛ ناشناخته = None."""
    return CATEGORY_ALIASES.get((raw or "").strip().lower())


# ───────────────────────────── بانک پرسش‌ها ─────────────────────────────
# نکته: ترتیب گزینه‌ها در هر پرسش عمداً متنوع است تا اگر روزی جای‌به‌جایی
# تصادفی خاموش شود، پاسخ درست همیشه گزینهٔ اول نباشد.


@dataclass(frozen=True)
class QuizQuestion:
    """یک پرسش چهارگزینه‌ای همراه با پاسخ درست و توضیح کوتاه."""

    qid: str
    category: str
    text: str
    options: tuple[str, ...]
    correct: int
    explanation: str


QUIZ_QUESTIONS: tuple[QuizQuestion, ...] = (
    # ── دانش و علم ────────────────────────────────────────────────────────
    QuizQuestion(
        "s1",
        "science",
        "کدام سیاره به «سیارهٔ سرخ» معروف است؟",
        ("زهره", "مریخ", "مشتری", "عطارد"),
        1,
        "مریخ به دلیل اکسید آهن فراوان در سطحش قرمز دیده می‌شود.",
    ),
    QuizQuestion(
        "s2",
        "science",
        "فراوان‌ترین گاز در جوّ زمین کدام است؟",
        ("اکسیژن", "کربن دی‌اکسید", "نیتروژن", "آرگون"),
        2,
        "حدود ۷۸ درصد جوّ زمین از نیتروژن ساخته شده است.",
    ),
    QuizQuestion(
        "s3",
        "science",
        "واحد اندازه‌گیری نیرو در دستگاه SI چیست؟",
        ("ژول", "وات", "پاسکال", "نیوتن"),
        3,
        "نیوتن واحد نیرو است؛ ژول واحد انرژی و وات واحد توان است.",
    ),
    QuizQuestion(
        "s4",
        "science",
        "سخت‌ترین مادهٔ طبیعی شناخته‌شده کدام است؟",
        ("الماس", "فولاد", "کوارتز", "گرانیت"),
        0,
        "الماس با سختی ۱۰ در مقیاس موس، سخت‌ترین مادهٔ طبیعی است.",
    ),
    QuizQuestion(
        "s5",
        "science",
        "کدام اندام هورمون انسولین تولید می‌کند؟",
        ("کبد", "پانکراس", "کلیه", "تیروئید"),
        1,
        "سلول‌های بتای پانکراس انسولین می‌سازند که قند خون را تنظیم می‌کند.",
    ),
    QuizQuestion(
        "s6",
        "science",
        "بزرگ‌ترین سیارهٔ منظومهٔ شمسی کدام است؟",
        ("زحل", "نپتون", "مشتری", "زمین"),
        2,
        "مشتری هم جرم و هم حجم بیشتری از همهٔ سیارات دیگر دارد.",
    ),
    QuizQuestion(
        "s7",
        "science",
        "کدام فلز در دمای اتاق مایع است؟",
        ("جیوه", "آلومینیوم", "سرب", "مس"),
        0,
        "جیوه تنها فلزی است که در دمای معمولی اتاق به شکل مایع دیده می‌شود.",
    ),
    QuizQuestion(
        "s8",
        "science",
        "مولکول آب از چند اتم تشکیل شده است؟",
        ("۲", "۴", "۳", "۵"),
        2,
        "هر مولکول آب از دو اتم هیدروژن و یک اتم اکسیژن ساخته شده است.",
    ),
    QuizQuestion(
        "s9",
        "science",
        "نور خورشید در حدود چه مدتی به زمین می‌رسد؟",
        ("حدود ۸ ثانیه", "حدود ۸ دقیقه", "حدود ۸ ساعت", "حدود ۸۰ دقیقه"),
        1,
        "فاصلهٔ زمین تا خورشید حدود ۱۵۰ میلیون کیلومتر است و نور در حدود ۸ دقیقه طی می‌کند.",
    ),
    QuizQuestion(
        "s10",
        "science",
        "کدام سیاره حلقه‌های بسیار معروف و پهن دارد؟",
        ("مریخ", "زحل", "عطارد", "زهره"),
        1,
        "زحل با حلقه‌های یخی و سنگی‌اش شناخته‌شده‌ترین سیارهٔ حلقه‌دار است.",
    ),
    # ── تاریخ ─────────────────────────────────────────────────────────────
    QuizQuestion(
        "h1",
        "history",
        "بنیان‌گذار امپراتوری هخامنشی چه کسی بود؟",
        ("داریوش بزرگ", "کوروش بزرگ", "خشایارشا", "اردشیر بابکان"),
        1,
        "کوروش بزرگ با فتح ماد و سپس بابل، پایه‌های امپراتوری هخامنشی را بنا نهاد.",
    ),
    QuizQuestion(
        "h2",
        "history",
        "ساخت تخت جمشید از دورهٔ کدام پادشاه آغاز شد؟",
        ("کوروش بزرگ", "خشایارشا", "داریوش بزرگ", "اردشیر سوم"),
        2,
        "داریوش اول ساخت مجموعهٔ تخت جمشید را آغاز کرد و جانشینانش آن را کامل کردند.",
    ),
    QuizQuestion(
        "h3",
        "history",
        "جنگ جهانی دوم در چه سالی پایان یافت؟",
        ("۱۹۱۸", "۱۹۳۹", "۱۹۴۵", "۱۹۵۰"),
        2,
        "جنگ جهانی دوم با تسلیم آلمان و ژاپن در سال ۱۹۴۵ به پایان رسید.",
    ),
    QuizQuestion(
        "h4",
        "history",
        "دیوار برلین در چه سالی فرو ریخت؟",
        ("۱۹۶۱", "۱۹۷۹", "۱۹۸۹", "۱۹۹۱"),
        2,
        "فروپاشی دیوار برلین در نوامبر ۱۹۸۹ از نمادهای پایان جنگ سرد شد.",
    ),
    QuizQuestion(
        "h5",
        "history",
        "نخستین انسانی که روی کرهٔ ماه قدم گذاشت چه نام داشت؟",
        ("یوری گاگارین", "باز آلدرین", "نیل آرمسترانگ", "مایکل کالینز"),
        2,
        "نیل آرمسترانگ در مأموریت آپولو ۱۱ در سال ۱۹۶۹ روی ماه فرود آمد.",
    ),
    QuizQuestion(
        "h6",
        "history",
        "کریستف کلمب در چه سالی به قارهٔ آمریکا رسید؟",
        ("۱۴۵۳", "۱۴۹۲", "۱۵۰۰", "۱۵۱۹"),
        1,
        "سفر نخست کلمب در سال ۱۴۹۲ با حمایت مالی اسپانیا انجام شد.",
    ),
    QuizQuestion(
        "h7",
        "history",
        "فرمان مشروطیت در دوران کدام پادشاه قاجار امضا شد؟",
        ("ناصرالدین‌شاه", "مظفرالدین‌شاه", "محمدعلی‌شاه", "احمدشاه"),
        1,
        "مظفرالدین‌شاه در سال ۱۹۰۶ فرمان مشروطیت را امضا کرد.",
    ),
    QuizQuestion(
        "h8",
        "history",
        "امپراتوری هخامنشی در سال ۳۳۰ پیش از میلاد به دست چه کسی فتح شد؟",
        ("نبوکدنصر", "اسکندر مقدونی", "خشایارشا", "روم باستان"),
        1,
        "اسکندر مقدونی در نبرد گوگمل بر داریوش سوم پیروز شد.",
    ),
    QuizQuestion(
        "h9",
        "history",
        "برج ایفل به مناسبت چه رویدادی ساخته شد؟",
        ("المپیک پاریس", "نمایشگاه جهانی پاریس", "جشن انقلاب فرانسه", "سالگرد ناپلئون"),
        1,
        "این برج برای نمایشگاه جهانی ۱۸۸۹ پاریس ساخته شد.",
    ),
    QuizQuestion(
        "h10",
        "history",
        "سازمان ملل متحد در چه سالی تأسیس شد؟",
        ("۱۹۱۹", "۱۹۳۵", "۱۹۴۵", "۱۹۵۷"),
        2,
        "سازمان ملل متحد پس از جنگ جهانی دوم، در سال ۱۹۴۵ تأسیس شد.",
    ),
    # ── جغرافیا ───────────────────────────────────────────────────────────
    QuizQuestion(
        "g1",
        "geography",
        "بلندترین قلهٔ جهان کدام است؟",
        ("کی۲", "اورست", "مون‌بلان", "دماوند"),
        1,
        "قلهٔ اورست در هیمالیا با ارتفاع حدود ۸۸۴۹ متر بلندترین نقطهٔ زمین است.",
    ),
    QuizQuestion(
        "g2",
        "geography",
        "بزرگ‌ترین اقیانوس کرهٔ زمین کدام است؟",
        ("اقیانوس اطلس", "اقیانوس هند", "اقیانوس آرام", "اقیانوس منجمد شمالی"),
        2,
        "اقیانوس آرام از همهٔ خشکی‌های زمین با هم بزرگ‌تر است.",
    ),
    QuizQuestion(
        "g3",
        "geography",
        "پهناورترین کشور جهان از نظر مساحت کدام است؟",
        ("کانادا", "چین", "روسیه", "آمریکا"),
        2,
        "روسیه با حدود ۱۷ میلیون کیلومتر مربع، پهناورترین کشور جهان است.",
    ),
    QuizQuestion(
        "g4",
        "geography",
        "پایتخت ژاپن کدام شهر است؟",
        ("توکیو", "اوساکا", "کیوتو", "سئول"),
        0,
        "توکیو از سال ۱۸۶۸ پایتخت ژاپن است و پیش از آن کیوتو بود.",
    ),
    QuizQuestion(
        "g5",
        "geography",
        "بزرگ‌ترین بیابان گرم جهان کدام است؟",
        ("بیابان گبی", "صحرای عربستان", "صحرای بزرگ آفریقا", "بیابان آتاکاما"),
        2,
        "صحرای بزرگ آفریقا با حدود ۹ میلیون کیلومتر مربع، بزرگ‌ترین بیابان گرم است.",
    ),
    QuizQuestion(
        "g6",
        "geography",
        "دریاچهٔ ارومیه در کدام استان ایران قرار دارد؟",
        ("آذربایجان شرقی", "آذربایجان غربی", "کردستان", "زنجان"),
        1,
        "این دریاچهٔ شور در استان آذربایجان غربی واقع شده است.",
    ),
    QuizQuestion(
        "g7",
        "geography",
        "شهر تاریخی پترا در کدام کشور قرار دارد؟",
        ("مصر", "اردن", "لبنان", "سوریه"),
        1,
        "پترا در جنوب اردن و از عجایب هفت‌گانهٔ جدید جهان است.",
    ),
    QuizQuestion(
        "g8",
        "geography",
        "کدام قاره هیچ کشور مستقلی ندارد؟",
        ("آفریقا", "اقیانوسیه", "جنوبگان", "آمریکای جنوبی"),
        2,
        "جنوبگان (قطب جنوب) هیچ حکومت یا کشور مستقلی ندارد.",
    ),
    QuizQuestion(
        "g9",
        "geography",
        "رود نیل در نهایت به کدام پیکرهٔ آبی می‌ریزد؟",
        ("دریای سرخ", "دریای مدیترانه", "اقیانوس هند", "دریای مرده"),
        1,
        "نیل با گذر از مصر به دریای مدیترانه می‌ریزد.",
    ),
    QuizQuestion(
        "g10",
        "geography",
        "کوچک‌ترین کشور جهان از نظر مساحت کدام است؟",
        ("موناکو", "واتیکان", "سان‌مارینو", "مالت"),
        1,
        "واتیکان با کمتر از نیم کیلومتر مربع، کوچک‌ترین کشور مستقل جهان است.",
    ),
    # ── ادبیات ────────────────────────────────────────────────────────────
    QuizQuestion(
        "l1",
        "literature",
        "سرایندهٔ شاهنامه چه کسی است؟",
        ("مولانا", "فردوسی", "نظامی", "سعدی"),
        1,
        "فردوسی، حماسه‌سرای بزرگ ایران، شاهنامه را در حدود سال ۴۰۰ هجری به پایان برد.",
    ),
    QuizQuestion(
        "l2",
        "literature",
        "کتاب «مثنوی معنوی» اثر کیست؟",
        ("حافظ", "عطار", "مولانا", "جامی"),
        2,
        "مولانا جلال‌الدین بلخی مثنوی معنوی را در شش دفتر سرود.",
    ),
    QuizQuestion(
        "l3",
        "literature",
        "«گلستان» نوشتهٔ کدام نویسندهٔ ایرانی است؟",
        ("سعدی", "فردوسی", "خیام", "ناصرخسرو"),
        0,
        "سعدی شیرازی گلستان را در سال ۶۵۶ هجری نوشت.",
    ),
    QuizQuestion(
        "l4",
        "literature",
        "رمان «بوف کور» اثر کیست؟",
        ("صادق هدایت", "صادق چوبک", "جلال آل‌احمد", "هوشنگ گلشیری"),
        0,
        "صادق هدایت این رمان را در سال ۱۳۱۵ منتشر کرد.",
    ),
    QuizQuestion(
        "l5",
        "literature",
        "رمان «سووشون» نوشتهٔ چه کسی است؟",
        ("فروغ فرخزاد", "سیمین دانشور", "غزاله علیزاده", "شهرنوش پارسی‌پور"),
        1,
        "سیمین دانشور، نخستین رمان‌نویس زن ایرانی، سووشون را در سال ۱۳۴۸ منتشر کرد.",
    ),
    QuizQuestion(
        "l6",
        "literature",
        "«مدیر مدرسه» از آثار کدام نویسنده است؟",
        ("جلال آل‌احمد", "صادق چوبک", "بزرگ علوی", "ابراهیم گلستان"),
        0,
        "جلال آل‌احمد این رمان را در سال ۱۳۳۷ نوشت.",
    ),
    QuizQuestion(
        "l7",
        "literature",
        "حافظ بیشتر عمر خود را در کدام شهر گذراند؟",
        ("اصفهان", "تبریز", "شیراز", "همدان"),
        2,
        "خواجه حافظ شیرازی در شیراز زاده شد و همان‌جا درگذشت.",
    ),
    QuizQuestion(
        "l8",
        "literature",
        "رمان بلند «کلیدر» نوشتهٔ چه کسی است؟",
        ("محمود دولت‌آبادی", "اسماعیل فصیح", "احمد محمود", "غلامحسین ساعدی"),
        0,
        "محمود دولت‌آبادی کلیدر را در ده جلد نوشت.",
    ),
    QuizQuestion(
        "l9",
        "literature",
        "رمان «چشم‌هایش» اثر کدام نویسنده است؟",
        ("بزرگ علوی", "صادق هدایت", "هوشنگ گلشیری", "احمد محمود"),
        0,
        "بزرگ علوی این رمان را در سال ۱۳۳۱ منتشر کرد.",
    ),
    QuizQuestion(
        "l10",
        "literature",
        "کتاب «کیمیاگر» نوشتهٔ چه کسی است؟",
        ("گابریل گارسیا مارکز", "پائولو کوئلیو", "اورهان پاموک", "خالد حسینی"),
        1,
        "پائولو کوئلیو نویسندهٔ برزیلی، کیمیاگر را در سال ۱۹۸۸ منتشر کرد.",
    ),
    # ── فناوری ────────────────────────────────────────────────────────────
    QuizQuestion(
        "t1",
        "technology",
        "مخفف HTML چیست؟",
        (
            "HyperText Markup Language",
            "High Tech Modern Language",
            "Home Tool Markup Logic",
            "Hyperlink Text Mode Layer",
        ),
        0,
        "HTML یعنی زبان نشانه‌گذاری فرامتن، پایهٔ ساخت صفحه‌های وب.",
    ),
    QuizQuestion(
        "t2",
        "technology",
        "مایکروسافت را چه کسی بنیان گذاشت؟",
        ("استیو جابز", "بیل گیتس", "مارک زاکربرگ", "لری پیج"),
        1,
        "بیل گیتس و پل آلن در سال ۱۹۷۵ مایکروسافت را تأسیس کردند.",
    ),
    QuizQuestion(
        "t3",
        "technology",
        "نام زبان برنامه‌نویسی پایتون از چه چیزی گرفته شده است؟",
        ("مار پیتون", "گروه کمدی مونتی پایتون", "نام یک دانشمند", "نام یک شرکت"),
        1,
        "گیدو فان روسم آن را به افتخار گروه کمدی مونتی پایتون نام‌گذاری کرد.",
    ),
    QuizQuestion(
        "t4",
        "technology",
        "مخفف GPU چیست؟",
        (
            "General Purpose Unit",
            "Graphics Processing Unit",
            "Global Power Unit",
            "Graphic Pixel Utility",
        ),
        1,
        "واحد پردازش گرافیکی، پردازندهٔ تخصصی محاسبات تصویری و موازی است.",
    ),
    QuizQuestion(
        "t5",
        "technology",
        "عدد دودویی ۱۰۱ در مبنای ده برابر با چه عددی است؟",
        ("۳", "۵", "۷", "۹"),
        1,
        "چون ۱×۴ + ۰×۲ + ۱×۱ برابر ۵ می‌شود.",
    ),
    QuizQuestion(
        "t6",
        "technology",
        "خطای ۴۰۴ در وب به چه معناست؟",
        ("عدم دسترسی", "صفحه پیدا نشد", "خطای سرور", "درخواست نامعتبر"),
        1,
        "کد ۴۰۴ یعنی سرور نشانی درخواستی را پیدا نکرده است.",
    ),
    QuizQuestion(
        "t7",
        "technology",
        "هستهٔ لینوکس ابتدا توسط چه کسی ساخته شد؟",
        ("ریچارد استالمن", "لینوس توروالدز", "دنیس ریچی", "کن تامسون"),
        1,
        "لینوس توروالدز در سال ۱۹۹۱ نخستین نسخهٔ هستهٔ لینوکس را منتشر کرد.",
    ),
    QuizQuestion(
        "t8",
        "technology",
        "مخفف API چیست؟",
        (
            "Application Programming Interface",
            "Advanced Program Input",
            "Automatic Process Integration",
            "Applied Protocol Index",
        ),
        0,
        "رابط برنامه‌نویسی کاربردی، قرارداد ارتباط نرم‌افزارها با یکدیگر است.",
    ),
    QuizQuestion(
        "t9",
        "technology",
        "کدام گزینه یک زبان برنامه‌نویسی است؟",
        ("Django", "PostgreSQL", "Rust", "Nginx"),
        2,
        "Rust یک زبان برنامه‌نویسی است؛ بقیه فریم‌ورک، پایگاه‌داده و وب‌سرور هستند.",
    ),
    QuizQuestion(
        "t10",
        "technology",
        "مهم‌ترین تفاوت HTTPS با HTTP چیست؟",
        ("سرعت بیشتر", "ارتباط رمزنگاری‌شده", "حجم کمتر", "نیاز به ثبت‌نام"),
        1,
        "HTTPS داده‌ها را با TLS رمزنگاری می‌کند تا استراق سمع ممکن نباشد.",
    ),
)


# ───────────────────────────── مدل‌های دور بازی ─────────────────────────────


@dataclass
class QuizRound:
    """یک پرسشِ در جریان؛ گزینه‌ها برای هر دور به‌طور تصادفی جابه‌جا شده‌اند."""

    token: str
    chat_id: int
    question: QuizQuestion
    options: tuple[str, ...]
    correct_index: int
    number: int
    total: int
    started_at: float
    deadline: float
    attempts: dict[int, str] = field(default_factory=dict)
    closed: bool = False
    winner_id: int | None = None
    winner_name: str = ""

    @property
    def is_open(self) -> bool:
        return not self.closed

    @property
    def correct_option(self) -> str:
        return self.options[self.correct_index]


@dataclass
class MatchState:
    """وضعیت یک مسابقهٔ چندپرسشی در یک چت."""

    chat_id: int
    category: str | None
    total: int
    number: int = 1
    used: set[str] = field(default_factory=set)
    points: dict[int, int] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    correct: dict[int, int] = field(default_factory=dict)
    answered: dict[int, int] = field(default_factory=dict)
    finished: bool = False


@dataclass(frozen=True)
class AnswerOutcome:
    """نتیجهٔ یک تلاش برای پاسخ؛ لایهٔ تلگرام بر اساس ``kind`` پیام می‌سازد."""

    kind: str  # correct | wrong | locked | closed | no_round | invalid_option
    round: QuizRound | None = None
    display_name: str = ""
    points: int = 0
    speed_bonus: int = 0
    streak_bonus: int = 0
    streak: int = 0
    total_score: int = 0
    option_text: str = ""
    correct_text: str = ""
    explanation: str = ""


def _validate_bank(questions: tuple[QuizQuestion, ...]) -> None:
    """اعتبارسنجی بانک پرسش در زمان import تا دادهٔ خراب هرگز به کاربر نرسد."""
    seen: set[str] = set()
    for question in questions:
        if question.qid in seen:
            raise ValueError(f"شناسهٔ تکراری پرسش: {question.qid}")
        seen.add(question.qid)
        if question.category not in QUIZ_CATEGORIES:
            raise ValueError(f"دستهٔ ناشناخته در پرسش {question.qid}: {question.category}")
        if len(question.options) != 4:
            raise ValueError(f"پرسش {question.qid} باید دقیقاً ۴ گزینه داشته باشد.")
        if not 0 <= question.correct < 4:
            raise ValueError(f"شمارهٔ پاسخ درست پرسش {question.qid} معتبر نیست.")
        if len(set(question.options)) != 4:
            raise ValueError(f"گزینه‌های تکراری در پرسش {question.qid}.")
        if not question.explanation.strip():
            raise ValueError(f"پرسش {question.qid} توضیح ندارد.")


_validate_bank(QUIZ_QUESTIONS)


# ───────────────────────────── موتور مسابقه ─────────────────────────────


class QuizEngine:
    """مدیریت مسابقه‌ها و امتیازها؛ کاملاً همگام و مستقل از تلگرام."""

    def __init__(
        self,
        state_dir: str | Path = ".state",
        *,
        questions: tuple[QuizQuestion, ...] = QUIZ_QUESTIONS,
        round_seconds: float = 30.0,
        questions_per_match: int = 5,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not questions:
            raise ValueError("بانک پرسش خالی است.")
        if round_seconds <= 0:
            raise ValueError("زمان هر دور باید مثبت باشد.")
        if questions_per_match < 1:
            raise ValueError("تعداد پرسش هر مسابقه باید حداقل ۱ باشد.")
        _validate_bank(tuple(questions))
        self._questions = tuple(questions)
        self._round_seconds = float(round_seconds)
        self._per_match = int(questions_per_match)
        self._rng = rng or random.Random()
        self._clock = clock
        self._rounds: dict[int, QuizRound] = {}
        self._matches: dict[int, MatchState] = {}
        self._players: dict[int, dict[int, dict[str, Any]]] = {}
        self.state_dir = Path(state_dir)
        self.file_path = self.state_dir / "quiz_scores.json"
        self._load()

    # ---------------------------------------------------------------- وضعیت دور

    @property
    def round_seconds(self) -> float:
        return self._round_seconds

    @property
    def questions_per_match(self) -> int:
        return self._per_match

    def remaining_seconds(self, round_: QuizRound) -> float:
        """ثانیهٔ باقی‌ماندهٔ دور؛ هرگز منفی نمی‌شود."""
        return max(0.0, round_.deadline - self._clock())

    def current_round(self, chat_id: int) -> QuizRound | None:
        return self._rounds.get(chat_id)

    def match_state(self, chat_id: int) -> MatchState | None:
        return self._matches.get(chat_id)

    # ---------------------------------------------------------------- شروع و پایان

    def start_match(
        self, chat_id: int, category: str | None = None, length: int | None = None
    ) -> QuizRound:
        """آغاز یک مسابقهٔ تازه؛ مسابقهٔ قبلی همان چت جایگزین می‌شود.

        ``length`` طول دلخواه مسابقه است؛ ``None`` یعنی مقدار پیش‌فرض تنظیمات.
        """
        if category is not None and category not in QUIZ_CATEGORIES:
            raise ValueError(f"دستهٔ ناشناخته: {category}")
        total = self._per_match if length is None else max(1, int(length))
        match = MatchState(
            chat_id=chat_id,
            category=category,
            total=total,
        )
        self._matches[chat_id] = match
        round_ = self._make_round(chat_id, match)
        return round_

    def stop_match(self, chat_id: int) -> MatchState | None:
        """پایان دادن دستی به مسابقه؛ دور باز بسته می‌شود."""
        round_ = self._rounds.get(chat_id)
        if round_ is not None:
            round_.closed = True
        match = self._matches.pop(chat_id, None)
        self._rounds.pop(chat_id, None)
        if match is not None:
            match.finished = True
        return match

    def close_round(self, chat_id: int) -> QuizRound | None:
        """بستن دور فعلی (مثلاً با پایان زمان)؛ اگر دور بازی نبود None."""
        round_ = self._rounds.get(chat_id)
        if round_ is None or round_.closed:
            return None
        round_.closed = True
        return round_

    def next_question(self, chat_id: int) -> QuizRound | None:
        """پرسش بعدی مسابقه؛ اگر دور قبلی باز است یا مسابقه تمام شده None."""
        match = self._matches.get(chat_id)
        if match is None or match.finished:
            return None
        current = self._rounds.get(chat_id)
        if current is not None and not current.closed:
            return None
        if match.number >= match.total:
            match.finished = True
            return None
        match.number += 1
        return self._make_round(chat_id, match)

    # ---------------------------------------------------------------- پاسخ‌دهی

    def answer(
        self,
        chat_id: int,
        user_id: int,
        display_name: str,
        option_index: int,
    ) -> AnswerOutcome:
        """ثبت پاسخ یک بازیکن؛ هر بازیکن در هر دور فقط یک شانس دارد.

        پاسخ درست دور را می‌بندد و امتیاز می‌دهد؛ پاسخ نادرست بازیکن را
        برای همین دور قفل می‌کند تا با آزمون‌وخطای چهارگزینه‌ای برنده نشود.
        """
        round_ = self._rounds.get(chat_id)
        name = (display_name or "بازیکن").strip()[:64]
        if round_ is None:
            return AnswerOutcome("no_round")
        if round_.closed:
            return AnswerOutcome("closed", round_)
        if not 0 <= option_index < len(round_.options):
            return AnswerOutcome("invalid_option", round_)

        previous = round_.attempts.get(user_id)
        if previous is not None:
            return AnswerOutcome("locked", round_, display_name=name)

        chosen = round_.options[option_index]
        if option_index != round_.correct_index:
            round_.attempts[user_id] = "wrong"
            player = self._player(chat_id, user_id, name)
            player["streak"] = 0
            player["answered"] = int(player.get("answered", 0)) + 1
            match = self._matches.get(chat_id)
            if match is not None:
                match.names[user_id] = name
                match.answered[user_id] = match.answered.get(user_id, 0) + 1
            self._save()
            return AnswerOutcome(
                "wrong",
                round_,
                display_name=name,
                streak=0,
                total_score=int(player.get("score", 0)),
                option_text=chosen,
            )

        # پاسخ درست: بستن دور و محاسبهٔ امتیاز
        round_.attempts[user_id] = "correct"
        round_.closed = True
        round_.winner_id = user_id
        round_.winner_name = name

        remaining = self.remaining_seconds(round_)
        speed_ratio = remaining / self._round_seconds if self._round_seconds > 0 else 0.0
        speed_bonus = max(0, min(10, int(round(10 * speed_ratio))))

        player = self._player(chat_id, user_id, name)
        player["name"] = name
        streak = int(player.get("streak", 0)) + 1
        player["streak"] = streak
        player["best_streak"] = max(int(player.get("best_streak", 0)), streak)
        streak_bonus = 0 if streak < 2 else min(15, 5 * (streak - 1))
        points = 10 + speed_bonus + streak_bonus
        player["score"] = int(player.get("score", 0)) + points
        player["correct"] = int(player.get("correct", 0)) + 1
        player["answered"] = int(player.get("answered", 0)) + 1

        match = self._matches.get(chat_id)
        if match is not None:
            match.points[user_id] = match.points.get(user_id, 0) + points
            match.names[user_id] = name
            match.correct[user_id] = match.correct.get(user_id, 0) + 1
            match.answered[user_id] = match.answered.get(user_id, 0) + 1

        self._save()
        return AnswerOutcome(
            "correct",
            round_,
            display_name=name,
            points=points,
            speed_bonus=speed_bonus,
            streak_bonus=streak_bonus,
            streak=streak,
            total_score=int(player.get("score", 0)),
            option_text=chosen,
            correct_text=round_.correct_option,
            explanation=round_.question.explanation,
        )

    # ---------------------------------------------------------------- جدول و جمع‌بندی

    def leaderboard(self, chat_id: int, limit: int = 10) -> list[dict[str, Any]]:
        """برترین بازیکنان یک چت، مرتب‌شده بر اساس امتیاز و تعداد پاسخ درست."""
        players = self._players.get(chat_id, {})
        rows = [
            {
                "user_id": user_id,
                "name": str(data.get("name", "بازیکن")),
                "score": int(data.get("score", 0)),
                "correct": int(data.get("correct", 0)),
                "answered": int(data.get("answered", 0)),
                "best_streak": int(data.get("best_streak", 0)),
            }
            for user_id, data in players.items()
        ]
        rows.sort(key=lambda row: (-row["score"], -row["correct"], row["name"]))
        return rows[:limit]

    def global_leaderboard(self, limit: int = 10) -> list[dict[str, Any]]:
        """برترین بازیکنان همهٔ چت‌ها (برای نمایش کلی در داشبورد)."""
        totals: dict[int, dict[str, Any]] = {}
        for players in self._players.values():
            for user_id, data in players.items():
                row = totals.setdefault(
                    user_id,
                    {
                        "user_id": user_id,
                        "name": str(data.get("name", "بازیکن")),
                        "score": 0,
                        "correct": 0,
                        "answered": 0,
                        "best_streak": 0,
                    },
                )
                row["score"] += int(data.get("score", 0))
                row["correct"] += int(data.get("correct", 0))
                row["answered"] += int(data.get("answered", 0))
                row["best_streak"] = max(int(row["best_streak"]), int(data.get("best_streak", 0)))
        rows = sorted(
            totals.values(),
            key=lambda row: (-row["score"], -row["correct"], row["name"]),
        )
        return rows[:limit]

    def match_summary(self, chat_id: int) -> dict[str, Any] | None:
        """خلاصهٔ مسابقهٔ فعلی/اخیر همین چت برای نمایش جمع‌بندی."""
        match = self._matches.get(chat_id)
        if match is None:
            return None
        players = [
            {
                "user_id": user_id,
                "name": match.names.get(user_id, "بازیکن"),
                "points": points,
                "correct": match.correct.get(user_id, 0),
                "answered": match.answered.get(user_id, 0),
            }
            for user_id, points in match.points.items()
        ]
        players.sort(key=lambda row: (-row["points"], -row["correct"], row["name"]))
        return {
            "total": match.total,
            "rounds_played": match.number,
            "category": match.category,
            "finished": match.finished,
            "players": players,
        }

    # ---------------------------------------------------------------- آمار عمومی

    def question_count(self, category: str | None = None) -> int:
        """تعداد پرسش‌های بانک (کل یا یک دسته)؛ برای نمایش در داشبورد."""
        if category is None:
            return len(self._questions)
        return sum(1 for question in self._questions if question.category == category)

    def reset_scores(self, chat_id: int) -> int:
        """پاک‌کردن کامل امتیازهای یک چت؛ تعداد بازیکنان حذف‌شده را برمی‌گرداند."""
        players = self._players.pop(chat_id, {})
        self._matches.pop(chat_id, None)
        self._rounds.pop(chat_id, None)
        if players:
            self._save()
        return len(players)

    # ---------------------------------------------------------------- ابزار داخلی

    def _make_round(self, chat_id: int, match: MatchState) -> QuizRound:
        pool = [
            question
            for question in self._questions
            if match.category is None or question.category == match.category
        ]
        if not pool:
            pool = list(self._questions)
        unused = [question for question in pool if question.qid not in match.used]
        if not unused:
            match.used.clear()
            unused = pool
        question = self._rng.choice(unused)
        match.used.add(question.qid)

        order = list(range(len(question.options)))
        self._rng.shuffle(order)
        options = tuple(question.options[index] for index in order)
        correct_index = order.index(question.correct)

        now = self._clock()
        round_ = QuizRound(
            token=uuid.uuid4().hex[:12],
            chat_id=chat_id,
            question=question,
            options=options,
            correct_index=correct_index,
            number=match.number,
            total=match.total,
            started_at=now,
            deadline=now + self._round_seconds,
        )
        self._rounds[chat_id] = round_
        return round_

    def _player(self, chat_id: int, user_id: int, name: str) -> dict[str, Any]:
        chat_players = self._players.setdefault(chat_id, {})
        player = chat_players.setdefault(
            user_id,
            {
                "name": name,
                "score": 0,
                "correct": 0,
                "answered": 0,
                "streak": 0,
                "best_streak": 0,
            },
        )
        if name:
            player["name"] = name
        return player

    # ---------------------------------------------------------------- ماندگاری

    def _load(self) -> None:
        try:
            if not self.file_path.exists():
                return
            with open(self.file_path, encoding="utf-8") as file:
                data = json.load(file)
        except Exception as exc:  # noqa: BLE001 - فایل خراب نباید ربات را زمین بزند
            log.warning("خواندن جدول امتیاز مسابقه ناموفق بود (%s)؛ از صفر شروع می‌کنیم.", exc)
            return

        chats = data.get("chats") if isinstance(data, dict) else None
        if not isinstance(chats, dict):
            return
        for raw_chat_id, chat_data in chats.items():
            try:
                chat_id = int(raw_chat_id)
            except (TypeError, ValueError):
                continue
            users = chat_data.get("users") if isinstance(chat_data, dict) else None
            if not isinstance(users, dict):
                continue
            for raw_user_id, fields in users.items():
                try:
                    user_id = int(raw_user_id)
                except (TypeError, ValueError):
                    continue
                if not isinstance(fields, dict):
                    continue
                self._players.setdefault(chat_id, {})[user_id] = {
                    "name": str(fields.get("name", "بازیکن"))[:64],
                    "score": int(fields.get("score", 0) or 0),
                    "correct": int(fields.get("correct", 0) or 0),
                    "answered": int(fields.get("answered", 0) or 0),
                    "streak": int(fields.get("streak", 0) or 0),
                    "best_streak": int(fields.get("best_streak", 0) or 0),
                }

    def _save(self) -> None:
        """ذخیرهٔ اتمیک امتیازها؛ خطای دیسک بازی را متوقف نمی‌کند."""
        temp_name: str | None = None
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "chats": {
                    str(chat_id): {
                        "users": {str(user_id): dict(fields) for user_id, fields in players.items()}
                    }
                    for chat_id, players in self._players.items()
                },
            }
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.state_dir,
                prefix=".quiz_scores-",
                suffix=".tmp",
                delete=False,
            ) as file:
                temp_name = file.name
                json.dump(payload, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            with contextlib.suppress(OSError):
                os.chmod(temp_name, 0o600)
            Path(temp_name).replace(self.file_path)
            temp_name = None
        except Exception as exc:  # noqa: BLE001 - نبود دیسک نباید وسط مسابقه بشکند
            log.warning("ذخیرهٔ جدول امتیاز مسابقه ناموفق بود: %s", exc)
        finally:
            if temp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(temp_name)
