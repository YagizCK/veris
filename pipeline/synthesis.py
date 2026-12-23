"""
Adım 4: İki Katmanlı LLM Sentezi (doğrudan standart openai Python SDK + Pydantic v2).
- Ortak Katman (çevrimdışı, küme başına 1 kez DB'de önbelleklenir):
  `synthesize_facts` ve 1 tekrar haklı `repair_failed_synthesis`.
- Kişisel / İsteğe Bağlı Katman:
  `synthesize_implication` (kaynakta olmayan teknik özellik varsaymama kuralıyla)
  ve `synthesize_deep_dive` ("Analitik Derinleştirme" RAG çağrısı).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any

from pipeline.config import LLM_MODEL
from pipeline.schemas import (
    DeepDiveSynthesis,
    FactSynthesis,
    NewsItem,
    RepairSynthesis,
)
from pipeline.utils import call_llm_json

_ENGLISH_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "will", "can", "now", "new", "more", "into", "over", "about",
    "after", "your", "their", "our", "out", "how", "why", "what", "when",
    "talk", "each", "other", "years", "year", "worst", "best", "samples",
}
_TURKISH_CHARS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TURKISH_MARKERS = {
    "ve", "ile", "için", "olarak", "bir", "yeni", "da", "de", "bu", "daha",
    "çok", "kadar", "göre", "olan", "olanlar", "duyurdu", "tanıttı", "açtı",
    "sunduğu", "yayımladı", "başlattı", "ulaştı", "paylaştı", "geçti", "etti",
}


def looks_english_headline(headline: str) -> bool:
    """Başlığın Türkçe yerine İngilizce kaldığını hafif sözcüksel kural ile tespit eder."""
    text = (headline or "").strip()
    if not text:
        return False
    tokens = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", text.lower())
    if len(tokens) < 4:
        return False
    en_hits = sum(1 for t in tokens if t in _ENGLISH_STOPWORDS)
    tr_hits = sum(1 for t in tokens if t in _TURKISH_MARKERS)
    has_tr_chars = bool(_TURKISH_CHARS_RE.search(text))
    if en_hits >= 2 and tr_hits == 0 and not has_tr_chars:
        return True
    return en_hits >= 3 and en_hits > tr_hits * 2


def ensure_turkish_headline(
    client: Any,
    headline: str,
    usable_sources: Sequence[NewsItem],
) -> tuple[str, bool]:
    """İngilizce kalan başlığı kaynak olgularını değiştirmeden 1 kez Türkçeye çevirir."""
    if not looks_english_headline(headline):
        return headline, False

    src_titles = "\n".join(f"- {it.title}" for it in usable_sources[:3])
    system_prompt = (
        "Sen titiz bir Türkçe teknoloji editörüsün. Verilen başlığı anlamını, sayıları ve "
        "özel isimleri HİÇ değiştirmeden doğal ve net Türkçeye çevir. "
        "Çıktıyı YALNIZCA {\"headline\": \"...\"} biçiminde geçerli JSON olarak döndür."
    )
    user_prompt = f"""Kaynak Başlıkları:
{src_titles}

Türkçeleştirilecek Başlık:
{headline}"""
    try:
        cleaned, _, _ = call_llm_json(client, system_prompt, user_prompt, temperature=0.0)
        data = json.loads(cleaned)
        new_headline = str(data.get("headline") or "").strip()
        if new_headline and not looks_english_headline(new_headline):
            return new_headline, True
    except (ValueError, KeyError, TypeError):
        pass
    return headline, False


def format_sources_for_prompt(usable_sources: Sequence[NewsItem]) -> str:
    blocks = []
    for idx, it in enumerate(usable_sources):
        body = (it.full_text or it.summary_raw or "")[:2000]
        blocks.append(
            f"[Kaynak {idx} | {it.source_name}]\nBaşlık: {it.title}\nMetin: {body}"
        )
    return "\n\n---\n\n".join(blocks)


def synthesize_facts(
    client: Any, usable_sources: Sequence[NewsItem]
) -> tuple[FactSynthesis, dict[str, Any]]:
    """ORTAK KATMAN: Tüm kullanıcılar için tek sefer üretilir ve önbelleklenir."""
    joined_sources = format_sources_for_prompt(usable_sources)

    system_prompt = (
        "Sen kaynak temelli çalışan titiz bir teknoloji ve bilim editörüsün. "
        "Kurallar:\n"
        "1. Yalnızca verilen kaynak metinlerde açıkça yer alan olguları yaz; dışarıdan bilgi ekleme, abartma veya anlamı tersine çevirme.\n"
        "2. 'headline' mutlaka kaynak metinle birebir uyumlu, net, hatasız ve DOĞAL TÜRKÇE olsun "
        "(özel isimler ve ürün adları hariç ASLA İngilizce başlık bırakma; tek bir modele ait özelliği iki modele birden mal etme).\n"
        "3. 'claims' listesinde EN FAZLA 4 adet kısa ve atomik Türkçe olgusal cümle üret. "
        "Her cümle TEK bir kaynaktaki TEK bir somut olguya dayansın ve en fazla 25 kelime olsun.\n"
        "4. Kaynağın teknik formatı veya eksik içeriği hakkında ASLA iddia yazma; gürültü kaynağı yoksay.\n"
        "5. Çıktıyı YALNIZCA geçerli bir JSON nesnesi olarak döndür."
    )
    user_prompt = f"""Kaynaklar:
{joined_sources}

İstenen JSON şeması (claims en fazla 4 madde, her madde tek olgu ve <=25 kelime):
{{
  "headline": "kısa, net ve kaynakla birebir uyumlu Türkçe başlık",
  "claims": [
    {{"text": "yalnızca tek kaynaktaki somut olguya dayanan kısa Türkçe cümle", "source_idx": 0}}
  ]
}}"""

    cleaned, elapsed, thinking_off = call_llm_json(client, system_prompt, user_prompt)
    parsed = FactSynthesis.model_validate_json(cleaned)
    tr_headline, translated = ensure_turkish_headline(
        client, parsed.headline, usable_sources
    )
    if translated:
        parsed = FactSynthesis(headline=tr_headline, claims=parsed.claims)
    active_model = getattr(getattr(client, "config", None), "model", None) or os.getenv("LLM_MODEL", LLM_MODEL)
    active_provider = getattr(getattr(client, "config", None), "provider", "local")
    return parsed, {
        "layer": "offline_common_facts",
        "provider": active_provider,
        "model": active_model,
        "thinking_disabled_applied": thinking_off,
        "headline_translated": translated,
        "elapsed_sec": elapsed,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "raw_response": cleaned,
        "parsed": parsed.model_dump(),
    }


def repair_failed_synthesis(
    client: Any,
    usable_sources: Sequence[NewsItem],
    facts: FactSynthesis,
    verification: dict[str, Any],
) -> tuple[FactSynthesis, dict[str, Any]]:
    """Başlık veya iddialarda doğrulama hatası çıkarsa 1 kez hedefli düzeltme yapar."""
    joined_sources = format_sources_for_prompt(usable_sources)
    issues = []
    if not verification["headline_check"]["supported"]:
        issues.append(f'- BAŞLIK doğrulanamadı: "{facts.headline}"')
    for c in verification["claims"]:
        if not c["supported"] or c["unverified_numbers"]:
            issues.append(
                f'- İDDİA doğrulanamadı (entail={c["entailment"]}, contra={c["effective_contradiction"]}): "{c["text"]}"'
            )

    system_prompt = (
        "Sen kaynak doğrulama editörüsün. Sana verilen haber taslağındaki doğrulanamayan veya çelişkili "
        "kısımları YALNIZCA kaynak metne sadık kalarak düzelt. Başlık ve tüm iddialar MUTLAKA doğal Türkçe olsun "
        "(özel isimler hariç İngilizce başlık yazma). Kaynakta olmayan hiçbir bilgi ekleme. "
        "Çıktıyı YALNIZCA geçerli bir JSON nesnesi olarak döndür."
    )
    user_prompt = f"""Kaynaklar:
{joined_sources}

Mevcut Taslak:
{json.dumps(facts.model_dump(), ensure_ascii=False, indent=2)}

Tespit Edilen Doğrulama Sorunları:
{chr(10).join(issues)}

Görev: Sorunlu başlık veya iddiaları kaynak metne birebir uyacak şekilde düzelt (gerekirse sorunlu iddiayı kaynakta açıkça geçen başka bir somut olguyla değiştir). Aynı JSON şemasını döndür."""

    cleaned, elapsed, thinking_off = call_llm_json(client, system_prompt, user_prompt)
    repaired = RepairSynthesis.model_validate_json(cleaned)
    tr_headline, translated = ensure_turkish_headline(
        client, repaired.headline, usable_sources
    )
    repaired_facts = FactSynthesis(
        headline=tr_headline if translated else repaired.headline,
        claims=repaired.claims,
    )
    return repaired_facts, {
        "triggered_by_issues": issues,
        "elapsed_sec": elapsed,
        "thinking_disabled_applied": thinking_off,
        "headline_translated": translated,
        "raw_response": cleaned,
        "parsed": repaired_facts.model_dump(),
    }


def format_deep_dive_markdown(dd: DeepDiveSynthesis) -> str:
    sections: list[str] = []
    if dd.technical_context:
        sections.append(f"### Teknik Bağlam\n{dd.technical_context.strip()}")
    if dd.confirmed_details:
        bullets = "\n".join(f"- {d.strip()}" for d in dd.confirmed_details if d.strip())
        if bullets:
            sections.append(f"### Kaynaklarda Öne Çıkan Ek Detaylar\n{bullets}")
    if dd.open_questions:
        bullets = "\n".join(f"- {q.strip()}" for q in dd.open_questions if q.strip())
        if bullets:
            sections.append(f"### Kaynaklarda Henüz Netleşmeyen Noktalar\n{bullets}")
    if dd.domain_takeaway:
        sections.append(f"### Alanın İçin Teknik Değerlendirme\n{dd.domain_takeaway.strip()}")
    return "\n\n".join(sections)


def synthesize_deep_dive(
    client: Any,
    headline: str,
    claim_texts: Sequence[str],
    usable_sources: Sequence[NewsItem],
    user_profile: str,
) -> tuple[str, dict[str, Any]]:
    """
    İSTEĞE BAĞLI RAG KATMANI: Kart açıldığında kaynak metinlere dayalı
    'Analitik Derinleştirme' raporu üretir.
    """
    joined_sources = format_sources_for_prompt(usable_sources)
    claims_bullet = "\n".join(f"- {t}" for t in claim_texts)

    system_prompt = (
        "Sen kaynak temelli çalışan kıdemli bir teknik analistsin. "
        "Verilen orijinal kaynak metinlere ve doğrulanmış olgulara dayanarak Türkçe bir analitik derinleştirme yaz. "
        "KESİN KURALLAR:\n"
        "1. Yalnızca verilen kaynak metinlerde yer alan bilgileri kullan; kaynakta olmayan sayılar, performans değerleri, "
        "lisans türleri veya yerel çalıştırma/açık kaynak iddiaları ASLA uydurma.\n"
        "2. Kaynaklarda eksik bırakılan teknik ayrıntıları 'open_questions' altında dürüstçe belirt.\n"
        "3. Kısa, yoğun ve gürültüsüz bir teknik dil kullan.\n"
        "4. Çıktıyı YALNIZCA geçerli bir JSON nesnesi olarak döndür."
    )
    user_prompt = f"""Kullanıcı Odak Profili: {user_profile}

Doğrulanmış Başlık: {headline}
Doğrulanmış Olgular:
{claims_bullet}

Orijinal Kaynak Metinleri:
{joined_sources}

İstenen JSON şeması:
{{
  "technical_context": "Kaynak metinlere dayanan 2-4 cümlelik teknik bağlam.",
  "confirmed_details": ["Kaynakta geçen ek somut detay (en fazla 4 madde)"],
  "open_questions": ["Kaynaklarda henüz açıklanmayan veya netleşmeyen nokta (en fazla 3 madde)"],
  "domain_takeaway": "Kullanıcının odak alanı için kaynak sınırları içinde somut değerlendirme."
}}"""

    cleaned, elapsed, thinking_off = call_llm_json(
        client, system_prompt, user_prompt, temperature=0.15
    )
    parsed = DeepDiveSynthesis.model_validate_json(cleaned)
    markdown_text = format_deep_dive_markdown(parsed)
    return markdown_text, {
        "layer": "online_analytical_deep_dive",
        "elapsed_sec": elapsed,
        "thinking_disabled_applied": thinking_off,
        "raw_response": cleaned,
        "parsed": parsed.model_dump(),
    }
