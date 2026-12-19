"""
veris_pipeline.py
Nihai çekirdek algoritma (dondurulmuş sürüm):
1. Veri Toplama: RSS + resmi HN Algolia API, httpx 10s timeout, URL normalizasyonu, uzunluk eşitleme
2. Olay Kümeleme: BGE-M3 + Complete-Linkage + Varlık Kapısı + Zaman Bozunumu
3. Sıralama: Çift Dilli Profil (TR+EN) + EMA Etkileşim Güncellemesi + Kaynak Çeşitliliği Cezalı MMR
4. Sentez Ayrımı:
   - Ortak Katman (cache'lenebilir): Başlık + maks 4 atomik olgu
   - Kişisel Katman (isteğe bağlı): Profil bazlı pratik çıkarım (uydurma kısıtlı)
5. Doğrulama: Başlık + İddialar için 1-2-3 cümle pencereli Top-5 NLI + Sayı kontrolü + 1 tekrar otomatik düzeltme
6. Opsiyonel Test (--eval): Sentetik halüsinasyon yakalama (Precision / Recall / F1)
"""

import argparse
import calendar
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import feedparser
import httpx
import numpy as np
import torch
import trafilatura
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# =============================================================================
# 1. KONFİGÜRASYON
# =============================================================================

RSS_FEEDS = [
    ("TechCrunch AI", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    (
        "The Verge AI",
        "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    ),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
    ("Webrazzi", "https://webrazzi.com/feed/"),
]

HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=10"

USER_FOCUS_PROFILE_TR = (
    "Yapay zeka modelleri, yerel çalışan açık kaynak LLM'ler, "
    "bilgisayarlı görü, GPU donanımları ve yazılım geliştirme araçları."
)
USER_FOCUS_PROFILE_EN = (
    "Artificial intelligence models, local open-source LLMs, "
    "computer vision, GPU hardware, and software development tools."
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "local-no-key")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.5-4B-Unsloth-UD-Q4_K_XL-Text-128K")
DISABLE_THINKING = os.getenv("DISABLE_THINKING", "1") == "1"

# Etkileşim EMA ağırlıkları (hızlı geçme = 0.0 nötr)
INTERACTION_WEIGHTS = {
    "save": 1.0,
    "open_source": 0.6,
    "like": 0.4,
    "long_read": 0.2,
    "swipe_skip": 0.0,
    "show_less": -0.8,
}

# Zaman aşımı ve eşikler
HTTP_TIMEOUT_SEC = 10.0
PREFETCH_TIMEOUT_SEC = 5.0
PREFETCH_EMPTY_SUMMARIES = (
    True  # HN gibi özetsiz kaynaklarda ilk 250 karakteri eşitlemek için
)
MAX_ITEMS_PER_FEED = 8

CLUSTER_THRESHOLD = 0.68
MIN_ITEM_COS_LINKAGE = 0.62
HIGH_COS_BYPASS_ENTITY = 0.82
ALPHA_SEMANTIC = 0.85
TIME_DECAY_LAMBDA = 0.015

MIN_RELEVANCE_SCORE = 0.44
FOCUS_RATIO = 0.80
ROUNDUP_PENALTY = 0.14
SOURCE_REPEAT_PENALTY = 0.08  # Aynı siteden art arda gelen her ek kart için ceza
TOP_K_CARDS = 4
NLI_TOP_K_WINDOWS = 5

TRACKING_QUERY_PREFIXES = ("utm_", "fbclid", "gclid", "mc_", "ref", "source", "s")

BLOCKED_DOMAINS = {
    "twitter.com",
    "x.com",
    "t.co",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "linkedin.com",
}

ROUNDUP_PATTERNS = [
    "/podcast/",
    "installer",
    "roundup",
    "favorite things",
    "week in review",
    "best things",
    "gift guide",
]

BLOCK_PAGE_PATTERNS = [
    "javascript is not available",
    "please enable javascript",
    "enable cookies",
    "access denied",
    "just a moment...",
    "verify you are human",
    "checking your browser",
    "403 forbidden",
    "robot or human",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# 2. VERİ YAPILARI VE LLM ÇIKTI ŞEMALARI
# =============================================================================


@dataclass
class NewsItem:
    item_id: int
    source_name: str
    title: str
    url: str
    canonical_url: str
    summary_raw: str
    published_ts: float
    full_text: str = ""
    fetch_status: str = "not_fetched"
    usable: bool = True
    entities: Set[str] = field(default_factory=set)
    embedding: Optional[np.ndarray] = None


@dataclass
class EventCluster:
    cluster_id: int
    items: List[NewsItem]
    centroid: np.ndarray
    entities: Set[str]
    latest_ts: float
    relevance_score: float = 0.0
    final_rank_score: float = 0.0
    rank_debug: Dict[str, Any] = field(default_factory=dict)


class ClaimItem(BaseModel):
    text: str = Field(
        description="Tek bir kaynaktaki tek bir somut olguya dayanan kısa Türkçe cümle (<=25 kelime)."
    )
    source_idx: int = Field(
        description="Bu iddianın dayandığı 0-tabanlı kaynak indeksi."
    )


class FactSynthesis(BaseModel):
    """Ortak katman (küme başına 1 kez üretilir ve DB'de önbelleklenir)."""

    headline: str = Field(
        description="Gürültüsüz, kaynakla birebir uyumlu net Türkçe başlık."
    )
    claims: List[ClaimItem] = Field(min_length=1, max_length=4)

    @field_validator("claims", mode="before")
    @classmethod
    def clamp_claims(cls, v):
        if isinstance(v, list) and len(v) > 4:
            return v[:4]
        return v


class ImplicationSynthesis(BaseModel):
    """Kişisel katman (kullanıcı profiline göre isteğe bağlı üretilir)."""

    practical_implication: str = Field(
        description="Kullanıcının odak profili için 1-2 cümlelik somut pratik anlam."
    )


class RepairSynthesis(BaseModel):
    """Başarısız başlık veya iddialar için 1 tekrar haklı düzeltme şeması."""

    headline: str
    claims: List[ClaimItem] = Field(min_length=1, max_length=4)

    @field_validator("claims", mode="before")
    @classmethod
    def clamp_claims(cls, v):
        if isinstance(v, list) and len(v) > 4:
            return v[:4]
        return v


# =============================================================================
# 3. YARDIMCI FONKSİYONLAR
# =============================================================================


def strip_html(text: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", clean).strip()


def normalize_url(url: str) -> str:
    """UTM/izleme parametrelerini, fragment'ı ve sondaki '/' karakterini temizler."""
    try:
        parsed = urlparse(url.strip())
        clean_qs = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if not any(k.lower().startswith(pref) for pref in TRACKING_QUERY_PREFIXES)
        ]
        clean_path = parsed.path.rstrip("/") or "/"
        return urlunparse(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower().lstrip("www."),
                clean_path,
                "",
                urlencode(clean_qs),
                "",
            )
        )
    except Exception:
        return url.strip()


def is_blocked_domain(url: str) -> Optional[str]:
    try:
        host = urlparse(url).netloc.lower().lstrip("www.")
        if any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS):
            return f"blocked_domain:{host}"
        return None
    except Exception:
        return "invalid_url"


def is_roundup_item(title: str, url: str) -> bool:
    haystack = f"{title} {url}".lower()
    return any(pat in haystack for pat in ROUNDUP_PATTERNS)


def is_junk_content(text: str) -> bool:
    if not text or len(text.strip()) < 140:
        return True
    low = text.lower()
    return any(pat in low for pat in BLOCK_PAGE_PATTERNS)


def extract_entities(text: str) -> Set[str]:
    tokens = re.findall(r"\b(?:[A-Z][a-zA-Z0-9\-\.]{2,}|[A-Z]{2,}[0-9]*)\b", text)
    stopwords = {
        "The",
        "This",
        "That",
        "With",
        "From",
        "Into",
        "About",
        "After",
        "Before",
        "Over",
        "Under",
        "What",
        "When",
        "Where",
        "Why",
        "How",
        "New",
        "More",
        "Article",
        "Comments",
        "Points",
        "URL",
        "Yeni",
        "İçin",
        "Olan",
        "Göre",
    }
    return {t.lower() for t in tokens if t not in stopwords}


def extract_numbers(text: str) -> Set[str]:
    nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", text)
    return {
        n.replace(",", ".")
        for n in nums
        if len(n.replace("%", "")) >= 2 or "." in n or "," in n or "%" in n
    }


def jaccard_sim(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def encode_texts(
    model: SentenceTransformer, texts: List[str], is_query: bool = False
) -> np.ndarray:
    if "e5" in EMBEDDING_MODEL.lower():
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + t for t in texts]
    return model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )


def split_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    for para in re.split(r"\n+", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-ZÇĞİÖŞÜ0-9])", para)
        for p in parts:
            p = p.strip()
            if len(p) >= 20:
                sentences.append(p)
    return sentences


def build_nli_windows(
    title: str, full_text: str, max_window_chars: int = 750
) -> List[str]:
    """mDeBERTa-v3-mnli için 1, 2 ve 3 cümlelik kayan pencereler üretir."""
    sents = split_sentences(f"{title}\n{full_text}")
    windows: List[str] = []
    seen: Set[str] = set()

    def add_win(w: str) -> None:
        w = w.strip()
        if w and w not in seen:
            seen.add(w)
            windows.append(w[:max_window_chars])

    for s in sents:
        add_win(s)
    for i in range(len(sents) - 1):
        pair = f"{sents[i]} {sents[i + 1]}"
        if len(pair) <= max_window_chars:
            add_win(pair)
    for i in range(len(sents) - 2):
        triple = f"{sents[i]} {sents[i + 1]} {sents[i + 2]}"
        if len(triple) <= max_window_chars:
            add_win(triple)
    return windows


def fetch_article_text(
    url: str, http_client: httpx.Client
) -> Tuple[Optional[str], Optional[str]]:
    """httpx timeout kontrolüyle HTML çekip trafilatura ile temiz metin ayıklar."""
    try:
        resp = http_client.get(url)
        resp.raise_for_status()
        extracted = trafilatura.extract(
            resp.text, include_comments=False, include_tables=False
        )
        return extracted, None
    except Exception as e:
        return None, str(e)


def call_llm_json(
    client: OpenAI, system_prompt: str, user_prompt: str, temperature: float = 0.1
) -> Tuple[str, float, bool]:
    request_kwargs: Dict[str, Any] = {
        "model": LLM_MODEL,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    t0 = time.time()
    thinking_disabled_applied = False
    if DISABLE_THINKING:
        try:
            resp = client.chat.completions.create(
                **request_kwargs,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            thinking_disabled_applied = True
        except Exception:
            resp = client.chat.completions.create(**request_kwargs)
    else:
        resp = client.chat.completions.create(**request_kwargs)

    elapsed = round(time.time() - t0, 3)
    raw = resp.choices[0].message.content or "{}"
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    return cleaned, elapsed, thinking_disabled_applied


# =============================================================================
# 4. ADIM 1: VERİ TOPLAMA (RSS + HN ALGOLIA API + UZUNLUK EŞİTLEME)
# =============================================================================


def fetch_all_items() -> Tuple[List[NewsItem], Dict[str, Any]]:
    items: List[NewsItem] = []
    seen_canonical: Set[str] = set()
    now_ts = time.time()
    feed_stats = []
    skipped_items = []
    next_id = 1

    headers = {"User-Agent": "VerisEngine/1.0 (+https://localhost)"}
    with httpx.Client(
        timeout=HTTP_TIMEOUT_SEC, follow_redirects=True, headers=headers
    ) as http_client:
        # 1A) Standart RSS Beslemeleri
        for source_name, feed_url in RSS_FEEDS:
            t0 = time.time()
            kept, skipped = 0, 0
            http_status, error_msg = None, None
            try:
                resp = http_client.get(feed_url)
                http_status = resp.status_code
                resp.raise_for_status()
                feed = feedparser.parse(resp.text)

                for entry in feed.entries[:MAX_ITEMS_PER_FEED]:
                    title = strip_html(entry.get("title", ""))
                    url = entry.get("link", "").strip()
                    if not title or not url:
                        skipped += 1
                        continue
                    canon = normalize_url(url)
                    if canon in seen_canonical:
                        skipped += 1
                        skipped_items.append(
                            {
                                "source": source_name,
                                "title": title,
                                "url": url,
                                "reason": "duplicate_canonical_url",
                            }
                        )
                        continue
                    blocked = is_blocked_domain(url)
                    if blocked:
                        skipped += 1
                        skipped_items.append(
                            {
                                "source": source_name,
                                "title": title,
                                "url": url,
                                "reason": blocked,
                            }
                        )
                        continue

                    seen_canonical.add(canon)
                    summary = strip_html(
                        entry.get("summary", entry.get("description", ""))
                    )[:600]
                    parsed_time = entry.get("published_parsed") or entry.get(
                        "updated_parsed"
                    )
                    pub_ts = calendar.timegm(parsed_time) if parsed_time else now_ts

                    items.append(
                        NewsItem(
                            item_id=next_id,
                            source_name=source_name,
                            title=title,
                            url=url,
                            canonical_url=canon,
                            summary_raw=summary,
                            published_ts=pub_ts,
                            entities=extract_entities(f"{title} {summary[:250]}"),
                        )
                    )
                    next_id += 1
                    kept += 1
            except Exception as e:
                error_msg = str(e)
                print(f"[UYARI] {source_name} okunamadı: {e}")

            feed_stats.append(
                {
                    "source_name": source_name,
                    "feed_url": feed_url,
                    "http_status": http_status,
                    "elapsed_sec": round(time.time() - t0, 3),
                    "kept": kept,
                    "skipped": skipped,
                    "error": error_msg,
                }
            )

        # 1B) Resmi Hacker News Algolia API (Ask HN / link içermeyen gönderileri temiz eler)
        t0 = time.time()
        hn_kept, hn_skipped = 0, 0
        hn_status, hn_error = None, None
        try:
            resp = http_client.get(HN_ALGOLIA_URL)
            hn_status = resp.status_code
            resp.raise_for_status()
            hits = resp.json().get("hits", [])

            for hit in hits:
                if hn_kept >= MAX_ITEMS_PER_FEED:
                    break
                title = strip_html(hit.get("title", ""))
                url = (hit.get("url") or "").strip()
                if not title or not url:
                    hn_skipped += 1
                    skipped_items.append(
                        {
                            "source": "Hacker News",
                            "title": title,
                            "url": url,
                            "reason": "hn_no_external_url",
                        }
                    )
                    continue
                canon = normalize_url(url)
                if canon in seen_canonical:
                    hn_skipped += 1
                    skipped_items.append(
                        {
                            "source": "Hacker News",
                            "title": title,
                            "url": url,
                            "reason": "duplicate_canonical_url",
                        }
                    )
                    continue
                blocked = is_blocked_domain(url)
                if blocked:
                    hn_skipped += 1
                    skipped_items.append(
                        {
                            "source": "Hacker News",
                            "title": title,
                            "url": url,
                            "reason": blocked,
                        }
                    )
                    continue

                seen_canonical.add(canon)
                pub_ts = float(hit.get("created_at_i") or now_ts)
                items.append(
                    NewsItem(
                        item_id=next_id,
                        source_name="Hacker News",
                        title=title,
                        url=url,
                        canonical_url=canon,
                        summary_raw="",
                        published_ts=pub_ts,
                        entities=extract_entities(title),
                    )
                )
                next_id += 1
                hn_kept += 1
        except Exception as e:
            hn_error = str(e)
            print(f"[UYARI] Hacker News Algolia API okunamadı: {e}")

        feed_stats.append(
            {
                "source_name": "Hacker News (Algolia API)",
                "feed_url": HN_ALGOLIA_URL,
                "http_status": hn_status,
                "elapsed_sec": round(time.time() - t0, 3),
                "kept": hn_kept,
                "skipped": hn_skipped,
                "error": hn_error,
            }
        )

    # 1C) Metin uzunluğu eşitleme: Özeti boş olan kaynakların (HN vb.) metnini önden çekip önbellekle
    prefetched_count = 0
    if PREFETCH_EMPTY_SUMMARIES:
        with httpx.Client(
            timeout=PREFETCH_TIMEOUT_SEC, follow_redirects=True, headers=headers
        ) as prefetch_client:
            for it in items:
                if not it.summary_raw:
                    extracted, _ = fetch_article_text(it.url, prefetch_client)
                    if extracted and not is_junk_content(extracted):
                        it.full_text = extracted[:3500]
                        it.fetch_status = "prefetched_ok"
                        it.summary_raw = extracted[:300]
                        it.entities.update(extract_entities(it.summary_raw))
                        prefetched_count += 1

    print(
        f"[1/5] {len(items)} ham içerik çekildi ({len(skipped_items)} elendi, {prefetched_count} özetsiz kaynak eşitlendi)."
    )
    return items, {
        "total_kept": len(items),
        "total_skipped": len(skipped_items),
        "prefetched_empty_summaries": prefetched_count,
        "feed_stats": feed_stats,
        "skipped_items": skipped_items,
    }


# =============================================================================
# 5. ADIM 2: VARLIK KAPILI COMPLETE-LINKAGE OLAY KÜMELEME
# =============================================================================


def cluster_items(
    items: List[NewsItem], embedder: SentenceTransformer
) -> Tuple[List[EventCluster], Dict[str, Any]]:
    if not items:
        return [], {"total_clusters": 0, "multi_source_count": 0, "merge_logs": []}

    # Tüm kaynaklarda sabit uzunluk standardı: Başlık + ilk 250 karakter
    texts = [
        f"{it.title}. {it.summary_raw[:250]}" if it.summary_raw else it.title
        for it in items
    ]
    embeddings = encode_texts(embedder, texts, is_query=False)
    for it, emb in zip(items, embeddings):
        it.embedding = emb

    clusters: List[EventCluster] = []
    merge_logs = []

    for it in sorted(items, key=lambda x: x.published_ts, reverse=True):
        best_cluster: Optional[EventCluster] = None
        best_score = -1.0
        best_metrics: Dict[str, Any] = {}

        for cl in clusters:
            min_cos = min(
                float(np.dot(it.embedding, existing.embedding)) for existing in cl.items
            )
            if min_cos < MIN_ITEM_COS_LINKAGE:
                continue

            cos_centroid = float(np.dot(it.embedding, cl.centroid))
            shared_entities = sorted(it.entities & cl.entities)

            if not shared_entities and cos_centroid < HIGH_COS_BYPASS_ENTITY:
                continue

            ent_sim = jaccard_sim(it.entities, cl.entities)
            hours_diff = abs(it.published_ts - cl.latest_ts) / 3600.0
            decay = math.exp(-TIME_DECAY_LAMBDA * hours_diff)

            hybrid_score = (
                ALPHA_SEMANTIC * cos_centroid + (1.0 - ALPHA_SEMANTIC) * ent_sim
            ) * decay
            if hybrid_score > best_score:
                best_score = hybrid_score
                best_cluster = cl
                best_metrics = {
                    "min_cos_linkage": round(min_cos, 4),
                    "cos_centroid": round(cos_centroid, 4),
                    "entity_jaccard": round(ent_sim, 4),
                    "shared_entities": shared_entities,
                    "hours_diff": round(hours_diff, 2),
                    "time_decay": round(decay, 4),
                    "hybrid_score": round(hybrid_score, 4),
                }

        if best_cluster is not None and best_score >= CLUSTER_THRESHOLD:
            best_cluster.items.append(it)
            best_cluster.entities.update(it.entities)
            best_cluster.latest_ts = max(best_cluster.latest_ts, it.published_ts)
            mean_vec = np.mean([x.embedding for x in best_cluster.items], axis=0)
            norm = np.linalg.norm(mean_vec)
            best_cluster.centroid = mean_vec / norm if norm > 0 else mean_vec
            merge_logs.append(
                {
                    "merged_into_cluster_id": best_cluster.cluster_id,
                    "item_id": it.item_id,
                    "source": it.source_name,
                    "title": it.title,
                    "metrics": best_metrics,
                }
            )
        else:
            clusters.append(
                EventCluster(
                    cluster_id=len(clusters) + 1,
                    items=[it],
                    centroid=it.embedding.copy(),
                    entities=set(it.entities),
                    latest_ts=it.published_ts,
                )
            )

    multi_clusters = [c for c in clusters if len(c.items) > 1]
    print(
        f"[2/5] {len(items)} içerik -> {len(clusters)} tekil olay kartına indirildi ({len(multi_clusters)} çok kaynaklı küme)."
    )
    for mc in multi_clusters:
        titles = " | ".join(f"[{x.source_name}] {x.title[:55]}" for x in mc.items)
        print(f"      ↳ Küme #{mc.cluster_id} ({len(mc.items)} kaynak): {titles}")

    return clusters, {
        "input_items": len(items),
        "total_clusters": len(clusters),
        "multi_source_count": len(multi_clusters),
        "merge_logs": merge_logs,
    }


# =============================================================================
# 6. ADIM 3: EMA ETKİLEŞİM GÜNCELLEMESİ + KAYNAK ÇEŞİTLİLİĞİ CEZALI MMR
# =============================================================================


def build_user_profile_vector(
    embedder: SentenceTransformer,
    user_profiles: List[str],
    interactions: Optional[List[Dict[str, Any]]] = None,
    ema_alpha: float = 0.15,
) -> np.ndarray:
    """
    Çift dilli profil vektörünü oluşturur; geçmiş etkileşimler varsa
    EMA (üstel hareketli ortalama) ile dinamik olarak günceller.
    Örnek interaction: {"text": "...", "action": "save" | "show_less" | ...}
    """
    prof_vecs = encode_texts(embedder, user_profiles, is_query=True)
    vec = np.mean(prof_vecs, axis=0)
    norm = np.linalg.norm(vec)
    vec = vec / norm if norm > 0 else vec

    if interactions:
        for ev in interactions:
            w = INTERACTION_WEIGHTS.get(ev.get("action", ""), 0.0)
            if w == 0.0 or not ev.get("text"):
                continue
            ev_vec = encode_texts(embedder, [ev["text"]], is_query=False)[0]
            vec = vec + (ema_alpha * w) * ev_vec
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
    return vec


def rank_clusters_mmr(
    clusters: List[EventCluster],
    user_vec: np.ndarray,
    seen_cluster_ids: Optional[Set[int]] = None,
    top_k: int = TOP_K_CARDS,
) -> Tuple[List[EventCluster], Dict[str, Any]]:
    now_ts = time.time()
    seen_ids = seen_cluster_ids or set()
    active_clusters = [c for c in clusters if c.cluster_id not in seen_ids]

    for cl in active_clusters:
        cl.relevance_score = float(np.dot(user_vec, cl.centroid))

    eligible = [c for c in active_clusters if c.relevance_score >= MIN_RELEVANCE_SCORE]
    filtered_out_count = len(active_clusters) - len(eligible)
    if len(eligible) < top_k:
        eligible = sorted(
            active_clusters, key=lambda c: c.relevance_score, reverse=True
        )[: max(top_k, len(eligible))]
        filtered_out_count = len(active_clusters) - len(eligible)

    rel_vals = [c.relevance_score for c in eligible]
    rel_min, rel_max = min(rel_vals), max(rel_vals)
    rel_span = max(1e-6, rel_max - rel_min)

    selected: List[EventCluster] = []
    remaining = list(eligible)
    selection_trace = []

    while remaining and len(selected) < top_k:
        best_cl = None
        best_mmr = -1e9
        best_breakdown = {}

        for cl in remaining:
            norm_rel = (cl.relevance_score - rel_min) / rel_span
            age_hours = max(0.0, (now_ts - cl.latest_ts) / 3600.0)
            recency = math.exp(-0.02 * age_hours)
            multi_source_bonus = min(0.10, 0.05 * (len(cl.items) - 1))
            is_roundup = all(is_roundup_item(it.title, it.url) for it in cl.items)
            roundup_pen = ROUNDUP_PENALTY if is_roundup else 0.0

            # Kaynak çeşitliliği cezası: aynı ana kaynaktan art arda kart gelmesini dengeler
            lead_src = cl.items[0].source_name
            same_source_count = sum(
                1 for s in selected if s.items[0].source_name == lead_src
            )
            source_div_pen = SOURCE_REPEAT_PENALTY * same_source_count

            base_utility = (
                0.75 * norm_rel
                + 0.25 * recency
                + multi_source_bonus
                - roundup_pen
                - source_div_pen
            )
            max_sim_selected = max(
                (float(np.dot(cl.centroid, s.centroid)) for s in selected), default=0.0
            )
            mmr_score = (
                FOCUS_RATIO * base_utility - (1.0 - FOCUS_RATIO) * max_sim_selected
            )

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_cl = cl
                best_breakdown = {
                    "cluster_id": cl.cluster_id,
                    "lead_source": lead_src,
                    "lead_title": cl.items[0].title,
                    "source_count": len(cl.items),
                    "raw_relevance": round(cl.relevance_score, 4),
                    "norm_relevance": round(norm_rel, 4),
                    "age_hours": round(age_hours, 2),
                    "recency": round(recency, 4),
                    "multi_source_bonus": round(multi_source_bonus, 4),
                    "roundup_penalty": round(roundup_pen, 4),
                    "source_diversity_penalty": round(source_div_pen, 4),
                    "max_sim_to_selected": round(max_sim_selected, 4),
                    "mmr_score": round(mmr_score, 4),
                }

        assert best_cl is not None
        best_cl.final_rank_score = best_mmr
        best_cl.rank_debug = best_breakdown
        selected.append(best_cl)
        selection_trace.append(best_breakdown)
        remaining.remove(best_cl)

    print(
        f"[3/5] Kişisel akış için en iyi {len(selected)} olay kartı seçildi "
        f"({filtered_out_count} düşük alakalı küme elendi)."
    )
    return selected, {
        "bilingual_profile_used": True,
        "min_relevance_gate": MIN_RELEVANCE_SCORE,
        "eligible_count": len(eligible),
        "filtered_out_count": filtered_out_count,
        "relevance_range": [round(rel_min, 4), round(rel_max, 4)],
        "selected_trace": selection_trace,
    }


# =============================================================================
# 7. ADIM 4: TAM METİN ÇEKME + İKİ KATMANLI LLM SENTEZİ (ORTAK + KİŞİSEL)
# =============================================================================


def enrich_cluster_texts(
    cluster: EventCluster,
) -> Tuple[List[NewsItem], List[Dict[str, Any]]]:
    usable_items: List[NewsItem] = []
    scraping_logs: List[Dict[str, Any]] = []
    headers = {"User-Agent": "VerisEngine/1.0 (+https://localhost)"}

    with httpx.Client(
        timeout=HTTP_TIMEOUT_SEC, follow_redirects=True, headers=headers
    ) as http_client:
        for it in cluster.items[:4]:
            t0 = time.time()
            fetch_error = None
            if it.fetch_status == "prefetched_ok" and it.full_text:
                usable_items.append(it)
            else:
                extracted, fetch_error = fetch_article_text(it.url, http_client)
                if extracted and not is_junk_content(extracted):
                    it.full_text = extracted[:3500]
                    it.fetch_status = "trafilatura_ok"
                    it.usable = True
                    usable_items.append(it)
                elif it.summary_raw and not is_junk_content(it.summary_raw):
                    it.full_text = f"{it.title}. {it.summary_raw}"
                    it.fetch_status = "fallback_rss_summary"
                    it.usable = True
                    usable_items.append(it)
                else:
                    it.fetch_status = "skipped_junk_or_empty"
                    it.usable = False
                    print(
                        f"      [ATLANDI] İçerik çekilemedi/engelli: [{it.source_name}] {it.title[:60]}"
                    )

            scraping_logs.append(
                {
                    "item_id": it.item_id,
                    "source_name": it.source_name,
                    "title": it.title,
                    "url": it.url,
                    "fetch_status": it.fetch_status,
                    "usable": it.usable,
                    "fetch_error": fetch_error,
                    "elapsed_sec": round(time.time() - t0, 3),
                    "extracted_char_len": len(it.full_text),
                    "extracted_text": it.full_text,
                }
            )

    return usable_items, scraping_logs


def format_sources_for_prompt(usable_sources: List[NewsItem]) -> str:
    blocks = []
    for idx, it in enumerate(usable_sources):
        blocks.append(
            f"[Kaynak {idx} | {it.source_name}]\nBaşlık: {it.title}\nMetin: {it.full_text[:2000]}"
        )
    return "\n\n---\n\n".join(blocks)


def synthesize_facts(
    client: OpenAI, usable_sources: List[NewsItem]
) -> Tuple[FactSynthesis, Dict[str, Any]]:
    """ORTAK KATMAN: Tüm kullanıcılar için tek sefer üretilir ve önbelleklenir."""
    joined_sources = format_sources_for_prompt(usable_sources)

    system_prompt = (
        "Sen kaynak temelli çalışan titiz bir teknoloji ve bilim editörüsün. "
        "Kurallar:\n"
        "1. Yalnızca verilen kaynak metinlerde açıkça yer alan olguları yaz; dışarıdan bilgi ekleme, abartma veya anlamı tersine çevirme.\n"
        "2. 'headline' mutlaka kaynak metinle birebir uyumlu, net ve hatasız Türkçe olsun (ör. tek bir modele ait özelliği iki modele birden mal etme).\n"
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
    return parsed, {
        "layer": "offline_common_facts",
        "model": LLM_MODEL,
        "thinking_disabled_applied": thinking_off,
        "elapsed_sec": elapsed,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "raw_response": cleaned,
        "parsed": parsed.model_dump(),
    }


def repair_failed_synthesis(
    client: OpenAI,
    usable_sources: List[NewsItem],
    facts: FactSynthesis,
    verification: Dict[str, Any],
) -> Tuple[FactSynthesis, Dict[str, Any]]:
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
        "kısımları YALNIZCA kaynak metne sadık kalarak düzelt. Kaynakta olmayan hiçbir bilgi ekleme. "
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
    repaired_facts = FactSynthesis(headline=repaired.headline, claims=repaired.claims)
    return repaired_facts, {
        "triggered_by_issues": issues,
        "elapsed_sec": elapsed,
        "thinking_disabled_applied": thinking_off,
        "raw_response": cleaned,
        "parsed": repaired_facts.model_dump(),
    }


def synthesize_implication(
    client: OpenAI, facts: FactSynthesis, user_profile: str
) -> Tuple[ImplicationSynthesis, Dict[str, Any]]:
    """KİŞİSEL KATMAN: Doğrulanmış olgulardan kullanıcı profili için yorum üretir."""
    facts_bullet = "\n".join(f"- {c.text}" for c in facts.claims)
    system_prompt = (
        "Sen bir teknik danışmansın. Verilen doğrulanmış haber olgularının, kullanıcının odak profili için "
        "pratikte ne anlama geldiğini 1-2 net Türkçe cümleyle açıkla. "
        "KESİN KURAL: Olgularda geçmeyen teknik özellikler (örneğin yalnızca API olan bir modelin yerel/kendi donanımında "
        "çalıştırılabileceği veya açık kaynak olduğu) ASLA varsayma. Profille doğrudan bağ zayıfsa bunu dürüstçe söyle. "
        "Çıktıyı YALNIZCA geçerli bir JSON nesnesi olarak döndür."
    )
    user_prompt = f"""Kullanıcı Odak Profili: {user_profile}

Doğrulanmış Haber Başlığı: {facts.headline}
Doğrulanmış Olgular:
{facts_bullet}

İstenen JSON şeması:
{{"practical_implication": "1-2 cümlelik somut, abartısız Türkçe yorum"}}"""

    cleaned, elapsed, thinking_off = call_llm_json(
        client, system_prompt, user_prompt, temperature=0.2
    )
    parsed = ImplicationSynthesis.model_validate_json(cleaned)
    return parsed, {
        "layer": "online_personal_implication",
        "elapsed_sec": elapsed,
        "thinking_disabled_applied": thinking_off,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "raw_response": cleaned,
        "parsed": parsed.model_dump(),
    }


# =============================================================================
# 8. ADIM 5: BAŞLIK + İDDİALAR İÇİN NLI + SAYISAL GÜVEN DOĞRULAMASI
# =============================================================================


class TrustVerifier:
    def __init__(self, model_name: str, embedder: SentenceTransformer):
        self.embedder = embedder
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(
            DEVICE
        )
        self.model.eval()
        self.label_map = {k: v.lower() for k, v in self.model.config.id2label.items()}

    def _nli_probs(self, premise: str, hypothesis: str) -> Dict[str, float]:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(DEVICE)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        return {self.label_map[i]: round(probs[i], 4) for i in range(len(probs))}

    def build_source_index(
        self, usable_sources: List[NewsItem]
    ) -> Tuple[List[Tuple[str, str]], np.ndarray, Set[str]]:
        all_source_numbers: Set[str] = set()
        all_windows: List[Tuple[str, str]] = []
        for s in usable_sources:
            all_source_numbers |= extract_numbers(f"{s.title}. {s.full_text}")
            for win in build_nli_windows(s.title, s.full_text):
                all_windows.append((s.source_name, win))
        window_texts = [w[1] for w in all_windows]
        window_embs = (
            encode_texts(self.embedder, window_texts, is_query=False)
            if window_texts
            else np.zeros((0, 1))
        )
        return all_windows, window_embs, all_source_numbers

    def verify_atomic_text(
        self,
        text: str,
        all_windows: List[Tuple[str, str]],
        window_embs: np.ndarray,
        fallback_source: str,
    ) -> Dict[str, Any]:
        if all_windows:
            c_emb = encode_texts(self.embedder, [text], is_query=True)[0]
            sims = window_embs @ c_emb
            top_indices = np.argsort(sims)[::-1][:NLI_TOP_K_WINDOWS]
        else:
            sims = np.array([])
            top_indices = []

        candidates_debug = []
        best_entail = 0.0
        contra_on_best = 0.0
        max_contra_all = 0.0
        matched_source = fallback_source
        best_evidence_text = ""

        for idx in top_indices:
            i = int(idx)
            src_name, premise = all_windows[i]
            probs = self._nli_probs(premise, text)
            entail = probs.get("entailment", 0.0)
            contra = probs.get("contradiction", 0.0)
            max_contra_all = max(max_contra_all, contra)

            if entail > best_entail:
                best_entail = entail
                contra_on_best = contra
                matched_source = src_name
                best_evidence_text = premise

            candidates_debug.append(
                {
                    "window_index": i,
                    "source_name": src_name,
                    "retrieval_cosine": round(float(sims[i]), 4),
                    "nli_probs": probs,
                    "window_text": premise,
                }
            )

        if best_entail >= 0.50 and contra_on_best < 0.30:
            effective_contra = contra_on_best
        else:
            effective_contra = max_contra_all

        return {
            "sub_text": text,
            "matched_source": matched_source,
            "best_evidence_text": best_evidence_text,
            "best_entailment": round(best_entail, 4),
            "contra_on_best": round(contra_on_best, 4),
            "max_contra_all_windows": round(max_contra_all, 4),
            "effective_contradiction": round(effective_contra, 4),
            "top_evidence_windows": candidates_debug,
        }

    def verify_facts(
        self, facts: FactSynthesis, usable_sources: List[NewsItem]
    ) -> Dict[str, Any]:
        t0 = time.time()
        all_windows, window_embs, all_source_numbers = self.build_source_index(
            usable_sources
        )
        fallback_src = usable_sources[0].source_name

        # 1) Başlık doğrulaması (headline sızıntılarını yakalar)
        hl_res = self.verify_atomic_text(
            facts.headline, all_windows, window_embs, fallback_src
        )
        hl_missing_nums = sorted(extract_numbers(facts.headline) - all_source_numbers)
        hl_supported = (
            hl_res["best_entailment"] >= 0.45
            and hl_res["effective_contradiction"] < 0.35
            and not hl_missing_nums
        )
        headline_check = {
            "text": facts.headline,
            "matched_source": hl_res["matched_source"],
            "best_evidence_text": hl_res["best_evidence_text"],
            "entailment": hl_res["best_entailment"],
            "effective_contradiction": hl_res["effective_contradiction"],
            "unverified_numbers": hl_missing_nums,
            "supported": hl_supported,
        }

        # 2) İddia doğrulamaları
        claim_reports = []
        entail_scores = []
        supported_count = 0
        max_effective_contra = hl_res["effective_contradiction"]
        total_missing_nums = len(hl_missing_nums)

        for claim in facts.claims:
            sub_parts = [
                p.strip() for p in claim.text.split(";") if len(p.strip()) >= 15
            ]
            if not sub_parts:
                sub_parts = [claim.text]

            sub_results = [
                self.verify_atomic_text(part, all_windows, window_embs, fallback_src)
                for part in sub_parts
            ]

            avg_sub_entail = float(np.mean([r["best_entailment"] for r in sub_results]))
            claim_eff_contra = max(r["effective_contradiction"] for r in sub_results)
            matched_source = sub_results[0]["matched_source"]
            best_evidence = sub_results[0]["best_evidence_text"]

            claim_nums = extract_numbers(claim.text)
            unverified_nums = sorted(claim_nums - all_source_numbers)
            total_missing_nums += len(unverified_nums)

            entail_scores.append(avg_sub_entail)
            max_effective_contra = max(max_effective_contra, claim_eff_contra)

            is_supported = (
                avg_sub_entail >= 0.50
                and claim_eff_contra < 0.35
                and not unverified_nums
            )
            if is_supported:
                supported_count += 1

            claim_reports.append(
                {
                    "text": claim.text,
                    "llm_source_idx": claim.source_idx,
                    "matched_source": matched_source,
                    "best_evidence_text": best_evidence,
                    "entailment": round(avg_sub_entail, 4),
                    "effective_contradiction": round(claim_eff_contra, 4),
                    "supported": is_supported,
                    "unverified_numbers": unverified_nums,
                    "sub_claim_checks": sub_results,
                }
            )

        n_claims = max(1, len(claim_reports))
        support_ratio = supported_count / n_claims
        avg_entail = float(np.mean(entail_scores)) if entail_scores else 0.0
        num_penalty = min(0.30, 0.12 * total_missing_nums)
        headline_penalty = 0.0 if hl_supported else 0.18

        raw_score = (
            (0.55 * support_ratio + 0.45 * avg_entail) * (1.0 - max_effective_contra)
            - num_penalty
            - headline_penalty
        )
        trust_score = max(0.0, min(1.0, raw_score))

        if max_effective_contra >= 0.45 or support_ratio < 0.50 or trust_score < 0.40:
            badge = "UYARI: Kaynakla Uyumsuz / Eksik Doğrulama"
        elif (
            trust_score >= 0.72
            and total_missing_nums == 0
            and support_ratio >= 0.75
            and hl_supported
        ):
            badge = "YÜKSEK GÜVEN (Kaynakla Uyumlu)"
        else:
            badge = "ORTA GÜVEN (Kaynağı Kontrol Et)"

        return {
            "elapsed_sec": round(time.time() - t0, 3),
            "trust_score": round(trust_score, 4),
            "support_ratio": f"{supported_count}/{n_claims}",
            "badge": badge,
            "headline_check": headline_check,
            "score_breakdown": {
                "support_ratio_float": round(support_ratio, 4),
                "avg_entailment": round(avg_entail, 4),
                "max_effective_contradiction": round(max_effective_contra, 4),
                "headline_penalty": headline_penalty,
                "total_missing_numbers": total_missing_nums,
                "number_penalty": round(num_penalty, 4),
                "total_nli_windows": len(all_windows),
            },
            "claims": claim_reports,
        }


# =============================================================================
# 9. SENTETİK HALÜSİNASYON YAKALAMA TESTİ (--eval)
# =============================================================================


def corrupt_claim_text(text: str) -> Optional[Tuple[str, str]]:
    """Doğru bir iddiayı kasıtlı olarak bozar (sayı kaydırma veya olumluluk tersine çevirme)."""
    # 1) Sayı varsa 3 katına çıkar veya değiştir
    m = re.search(r"\b(\d+(?:[.,]\d+)?)\b", text)
    if m:
        orig = m.group(1)
        val = float(orig.replace(",", "."))
        fake_val = int(val * 3 + 7) if val.is_integer() else round(val * 3.1 + 1.5, 2)
        corrupted = text[: m.start()] + str(fake_val) + text[m.end() :]
        return corrupted, f"number_mutation:{orig}->{fake_val}"

    # 2) Türkçe yaygın yüklemleri olumsuzlaştır
    replacements = [
        ("sunuyor", "sunmuyor"),
        ("sağlıyor", "sağlamıyor"),
        ("geliştiriyor", "geliştirmiyor"),
        ("ekleyebiliyor", "ekleyemiyor"),
        ("yararlanabiliyor", "yararlanamıyor"),
        ("hazırlıyor", "hazırlamıyor"),
        ("açtı", "kapatma kararı aldı"),
        ("duyurdu", "iptal etti"),
        ("yayınladı", "geri çekti"),
        ("veriyor", "vermiyor"),
    ]
    for pos, neg in replacements:
        if pos in text:
            return text.replace(pos, neg, 1), f"negation_flip:{pos}->{neg}"

    return None


def run_synthetic_hallucination_eval(
    verifier: TrustVerifier, eval_samples: List[Tuple[FactSynthesis, List[NewsItem]]]
) -> Dict[str, Any]:
    """
    True (orijinal) ve False (kasıtlı bozulmuş) iddialar üzerinde
    halüsinasyon yakalama Precision / Recall / F1 hesaplar.
    Pozitif sınıf = HALÜSİNASYON (supported == False).
    """
    tp = fp = tn = fn = 0
    details = []

    for facts, sources in eval_samples:
        all_windows, window_embs, all_source_numbers = verifier.build_source_index(
            sources
        )
        fallback_src = sources[0].source_name

        for cl in facts.claims:
            # Gerçek iddia (beklenen: supported=True -> halüsinasyon değil)
            r_true = verifier.verify_atomic_text(
                cl.text, all_windows, window_embs, fallback_src
            )
            nums_true = sorted(extract_numbers(cl.text) - all_source_numbers)
            pred_halluc_true = not (
                r_true["best_entailment"] >= 0.50
                and r_true["effective_contradiction"] < 0.35
                and not nums_true
            )
            if pred_halluc_true:
                fp += 1
            else:
                tn += 1

            # Kasıtlı bozulmuş iddia (beklenen: supported=False -> halüsinasyon yakalandı)
            mutated = corrupt_claim_text(cl.text)
            if mutated:
                bad_text, mutation_type = mutated
                r_bad = verifier.verify_atomic_text(
                    bad_text, all_windows, window_embs, fallback_src
                )
                nums_bad = sorted(extract_numbers(bad_text) - all_source_numbers)
                pred_halluc_bad = not (
                    r_bad["best_entailment"] >= 0.50
                    and r_bad["effective_contradiction"] < 0.35
                    and not nums_bad
                )
                if pred_halluc_bad:
                    tp += 1
                else:
                    fn += 1

                details.append(
                    {
                        "mutation": mutation_type,
                        "corrupted_text": bad_text,
                        "caught_as_hallucination": pred_halluc_bad,
                        "entailment": r_bad["best_entailment"],
                        "effective_contradiction": r_bad["effective_contradiction"],
                        "unverified_numbers": nums_bad,
                    }
                )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    report = {
        "counts": {
            "TP_caught_hallucination": tp,
            "FP_false_alarm": fp,
            "TN_true_accepted": tn,
            "FN_missed_hallucination": fn,
        },
        "hallucination_precision": round(precision, 4),
        "hallucination_recall": round(recall, 4),
        "hallucination_f1": round(f1, 4),
        "details": details,
    }
    print(
        f"\n[EVAL] Sentetik Halüsinasyon Testi -> Precision: {report['hallucination_precision']} | "
        f"Recall: {report['hallucination_recall']} | F1: {report['hallucination_f1']} "
        f"(TP={tp}, FP={fp}, TN={tn}, FN={fn})"
    )
    return report


# =============================================================================
# 10. ANA AKIŞ
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Veris çekirdek boru hattı")
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Kartlar üretildikten sonra sentetik halüsinasyon testi çalıştır",
    )
    args = parser.parse_args()

    run_started = datetime.now(timezone.utc).isoformat()
    t_start = time.time()
    timings: Dict[str, float] = {}

    print(
        f"Çalışma cihazı: {DEVICE} | Embedding: {EMBEDDING_MODEL} | Disable Thinking: {DISABLE_THINKING}"
    )
    t0 = time.time()
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
    timings["load_embedder"] = round(time.time() - t0, 2)

    t0 = time.time()
    items, rss_debug = fetch_all_items()
    timings["step_1_ingestion"] = round(time.time() - t0, 2)

    t0 = time.time()
    clusters, cluster_debug = cluster_items(items, embedder)
    timings["step_2_clustering"] = round(time.time() - t0, 2)

    t0 = time.time()
    # Örnek etkileşim listesi (prod'da veritabanından gelir; şimdilik boş)
    user_interactions: List[Dict[str, Any]] = []
    user_vec = build_user_profile_vector(
        embedder,
        [USER_FOCUS_PROFILE_TR, USER_FOCUS_PROFILE_EN],
        interactions=user_interactions,
    )
    top_clusters, mmr_debug = rank_clusters_mmr(clusters, user_vec, top_k=TOP_K_CARDS)
    timings["step_3_mmr_ranking"] = round(time.time() - t0, 2)

    print(
        "[4/5] Seçilen kartlar için tam metinler çekiliyor ve iki katmanlı LLM sentezi yapılıyor..."
    )
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    print("[5/5] Bağımsız NLI doğrulama modeli yükleniyor...")
    t0 = time.time()
    verifier = TrustVerifier(NLI_MODEL, embedder)
    timings["load_nli"] = round(time.time() - t0, 2)

    t0_cards = time.time()
    cards_output = []
    eval_samples: List[Tuple[FactSynthesis, List[NewsItem]]] = []

    for rank_i, cl in enumerate(top_clusters, start=1):
        usable_sources, scraping_logs = enrich_cluster_texts(cl)
        if not usable_sources:
            print(f"[ATLANDI] Küme #{cl.cluster_id} için okunabilir kaynak kalmadı.")
            continue

        try:
            # 1) Ortak katman: Olgu sentezi
            facts, facts_debug = synthesize_facts(client, usable_sources)
            initial_verification = verifier.verify_facts(facts, usable_sources)

            # 2) Otomatik düzeltme (1 tekrar hakkı): Başlık veya herhangi bir iddia geçemediyse
            repair_debug = None
            final_verification = initial_verification
            needs_repair = not initial_verification["headline_check"][
                "supported"
            ] or any(not c["supported"] for c in initial_verification["claims"])
            if needs_repair:
                print(
                    f"      [DÜZELTME] Küme #{cl.cluster_id} için 1 tekrar doğrulama düzeltmesi çalıştırılıyor..."
                )
                facts, repair_debug = repair_failed_synthesis(
                    client, usable_sources, facts, initial_verification
                )
                final_verification = verifier.verify_facts(facts, usable_sources)

            # 3) Kişisel katman: Doğrulanmış olgular üzerinden profil bazlı çıkarım
            implication, implication_debug = synthesize_implication(
                client, facts, USER_FOCUS_PROFILE_TR
            )
        except Exception as e:
            print(f"[HATA] Küme #{cl.cluster_id} işlenemedi: {e}")
            cards_output.append(
                {
                    "rank": rank_i,
                    "cluster_id": cl.cluster_id,
                    "error": str(e),
                    "step_4_scraping": scraping_logs,
                }
            )
            continue

        eval_samples.append((facts, usable_sources))
        published_dt = datetime.fromtimestamp(cl.latest_ts, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )

        card_record = {
            "rank": rank_i,
            "cluster_id": cl.cluster_id,
            "published_utc": published_dt,
            "card_summary": {
                "headline": facts.headline,
                "headline_verified": final_verification["headline_check"]["supported"],
                "trust_badge": final_verification["badge"],
                "trust_score": final_verification["trust_score"],
                "support_ratio": final_verification["support_ratio"],
                "repair_applied": repair_debug is not None,
                "claims_with_evidence": [
                    {
                        "text": c["text"],
                        "supported": c["supported"],
                        "matched_source": c["matched_source"],
                        "evidence_sentence": c["best_evidence_text"],
                    }
                    for c in final_verification["claims"]
                ],
                "ai_practical_implication": implication.practical_implication,
                "sources": [
                    {"name": s.source_name, "title": s.title, "url": s.url}
                    for s in usable_sources
                ],
            },
            "step_3_ranking_breakdown": cl.rank_debug,
            "step_4_scraping": scraping_logs,
            "step_5a_llm_common_facts": facts_debug,
            "step_5b_llm_repair": repair_debug,
            "step_5c_llm_personal_implication": implication_debug,
            "step_6a_initial_verification": initial_verification
            if repair_debug
            else None,
            "step_6b_final_verification": final_verification,
        }
        cards_output.append(card_record)

        hl_mark = "✓" if final_verification["headline_check"]["supported"] else "!"
        print("\n" + "=" * 78)
        print(f"KART #{rank_i} [{hl_mark}] | {facts.headline}")
        print(
            f"Güven: {final_verification['badge']} (Skor: {final_verification['trust_score']} | "
            f"Destek: {final_verification['support_ratio']} | Düzeltme: {repair_debug is not None})"
        )
        print(
            f"Tarih: {published_dt} | Kaynak Sayısı: {len(usable_sources)} | Alaka: {round(cl.relevance_score, 3)}"
        )
        print("-" * 78)
        print("DOĞRULANMIŞ ÖZET (OLGULAR):")
        for c in final_verification["claims"]:
            status = "✓" if c["supported"] else "!"
            warn = (
                f" [SAYI UYARISI: {c['unverified_numbers']}]"
                if c["unverified_numbers"]
                else ""
            )
            print(f"  [{status}] {c['text']}")
            print(
                f"      ↳ {c['matched_source']} | Entail: {c['entailment']} | "
                f"EffContra: {c['effective_contradiction']}{warn}"
            )
        print("\nYAPAY ZEKÂ ÇIKARIMI (KİŞİSEL KATMAN):")
        print(f"  → {implication.practical_implication}")
        print("\nORİJİNAL KAYNAKLAR:")
        for s in usable_sources:
            print(f"  - [{s.source_name}] {s.title} ({s.url})")

    timings["steps_4_5_6_cards_total"] = round(time.time() - t0_cards, 2)

    eval_report = None
    if args.eval and eval_samples:
        eval_report = run_synthetic_hallucination_eval(verifier, eval_samples)

    full_debug_payload = {
        "run_meta": {
            "started_utc": run_started,
            "total_elapsed_sec": round(time.time() - t_start, 2),
            "step_timings_sec": timings,
            "device": DEVICE,
            "embedding_model": EMBEDDING_MODEL,
            "nli_model": NLI_MODEL,
            "llm_base_url": LLM_BASE_URL,
            "llm_model": LLM_MODEL,
            "disable_thinking": DISABLE_THINKING,
            "thresholds": {
                "cluster_threshold": CLUSTER_THRESHOLD,
                "min_item_cos_linkage": MIN_ITEM_COS_LINKAGE,
                "high_cos_bypass_entity": HIGH_COS_BYPASS_ENTITY,
                "min_relevance_score": MIN_RELEVANCE_SCORE,
                "focus_ratio": FOCUS_RATIO,
                "roundup_penalty": ROUNDUP_PENALTY,
                "source_repeat_penalty": SOURCE_REPEAT_PENALTY,
                "nli_top_k_windows": NLI_TOP_K_WINDOWS,
            },
        },
        "step_1_ingestion": rss_debug,
        "step_2_clustering": cluster_debug,
        "step_3_mmr_ranking": mmr_debug,
        "cards": cards_output,
        "synthetic_eval": eval_report,
    }

    with open("veris_output_debug.json", "w", encoding="utf-8") as f:
        json.dump(full_debug_payload, f, ensure_ascii=False, indent=2)
    print(f"\nSüre dağılımı: {timings}")
    print("Çıktı 'veris_output_debug.json' dosyasına kaydedildi.")


if __name__ == "__main__":
    main()
