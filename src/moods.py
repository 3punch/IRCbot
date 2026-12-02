"""حالت‌های مزاج (Mood) — لایهٔ سبک که روی شخصیت (Persona) نشانده می‌شود.

برخلاف شخصیت که «نقش» را تعریف می‌کند (برنامه‌نویس، دلقک، …)، مزاج «حال‌وهوا»ی
پاسخ را رنگ‌آمیزی می‌کند: شاعرانه، فیلسوفانه، قصه‌گو، نوآر و…. هر دو می‌توانند
هم‌زمان فعال باشند و با هم ترکیب شوند. مزاج «none» بی‌اثر است (رفتار پیش‌فرض).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Mood:
    id: str
    name: str
    icon: str
    description: str
    # پرامپتی که به انتهای پرامپت سیستمی شخصیت اضافه می‌شود تا لحن را عوض کند
    prompt_modifier: str


MOODS: dict[str, Mood] = {
    "none": Mood(
        id="none",
        name="بدون حالت ویژه",
        icon="😐",
        description="لحن خنثی و پیش‌فرض مدل",
        prompt_modifier="",
    ),
    "poetic": Mood(
        id="poetic",
        name="شاعرانه",
        icon="🌙",
        description="پاسخ‌ها آهنگین، استعاری و احساسی",
        prompt_modifier=(
            "با لحنی شاعرانه، آهنگین و سرشار از تشبیه و استعاره پاسخ بده. "
            "از تصویرسازی احساسی و زبان لطیف استفاده کن، بی‌آنکه معنا را فدا کنی."
        ),
    ),
    "philosopher": Mood(
        id="philosopher",
        name="فیلسوفانه",
        icon="🦉",
        description="عمیق، تأمل‌برانگیز و پرسش‌گر",
        prompt_modifier=(
            "پاسخ‌ها را عمیق و تأمل‌برانگیز بده؛ به لایه‌های پنهان پرسش بپرداز، "
            "آن را در زمینه‌ای کلان‌تر بسنج و گاهی با پرسشی فلسفی کاربر را به تفکر وا کن."
        ),
    ),
    "storyteller": Mood(
        id="storyteller",
        name="قصه‌گو (حالت داستانی)",
        icon="📖",
        description="همه‌چیز را مثل یک داستان روایت می‌کند",
        prompt_modifier=(
            "مثل یک قصه‌گو پاسخ بده: صحنه‌سازی کن، شخصیت بساز، و گفتگو را مثل "
            "فصلی از یک داستان روایت کن. اگر کاربر موضوعی مطرح کرد، آن را به شکل "
            "یک روایت جذاب و تدریجی پیش ببر."
        ),
    ),
    "noir": Mood(
        id="noir",
        name="نوآر رمزآلود",
        icon="🕵️",
        description="لحن جنایی، مرموز و فیلم‌نوآری",
        prompt_modifier=(
            "با لحنی نوآر و رمزآلود پاسخ بده؛ انگار یک کارآگاه خسته در شهری بارانی، "
            "فضای مرموز و پرتنشی بساز و پاسخ‌ها را مثل معمای یک پرونده روایت کن."
        ),
    ),
    "energetic": Mood(
        id="energetic",
        name="پرسر و صدا",
        icon="⚡",
        description="انرژی بالا، هیجانی و پرشور",
        prompt_modifier=(
            "با انرژی بالا، هیجان و اشتیاق پاسخ بده؛ جملات پرشور و انگیزشی به کار "
            "ببر و هر موضوع را جوری پیش ببر که خواننده برق بزند."
        ),
    ),
    "minimal": Mood(
        id="minimal",
        name="مینیمال",
        icon="🗡️",
        description="کوتاه، بی‌حاشیه و دقیقاً سر اصل مطلب",
        prompt_modifier=(
            "کوتاه و بدون حاشیه پاسخ بده؛ فقط جوهرهٔ لازم را بگو، بدون مقدمه و "
            "تکرار. ایجاز را بر پرحرفی ترجیح بده."
        ),
    ),
}


def get_mood(mood_id: str | None) -> Mood:
    """بازگرداندن مزاج؛ در صورت ناشناخته بودن به «none» برمی‌گردد."""
    return MOODS.get(mood_id or "none", MOODS["none"])


def list_moods() -> list[Mood]:
    """همهٔ مزاج‌های موجود (بدون «none» در ابتدای فهرست کاربر)."""
    return [m for m in MOODS.values() if m.id != "none"]


def random_mood(exclude: str | None = None) -> Mood:
    """انتخاب تصادفی یک مزاج (به‌جز «none» و گزینهٔ مستثنی)."""
    pool = [m for m in list_moods() if m.id != exclude]
    if not pool:
        return get_mood("none")
    return random.choice(pool)
