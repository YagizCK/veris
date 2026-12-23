"""
Adım 1: Veri Toplama (RSS/Atom + resmi HN Algolia API) ve tam metin zenginleştirme.
veris_pipeline.py'deki 10s httpx zaman aşımı, URL normalizasyonu, BLOCKED_DOMAINS,
BLOCK_PAGE_PATTERNS ve özetsiz kaynaklarda 250 karakterlik prefetch eşitleme kuralları korunur.
"""

from __future__ import annotations

import calendar
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import feedparser
import httpx

from pipeline.config import (
    DEFAULT_RSS_FEEDS,
    HN_ALGOLIA_URL,
    HTTP_TIMEOUT_SEC,
    MAX_ITEMS_PER_FEED,
    PREFETCH_EMPTY_SUMMARIES,
    PREFETCH_TIMEOUT_SEC,
    USER_AGENT,
)
from pipeline.schemas import EventCluster, NewsItem, SourceSpec
from pipeline.utils import (
    extract_entities,
    fetch_article_text,
    is_blocked_domain,
    is_junk_content,
    normalize_url,
    strip_html,
)


def default_source_specs() -> list[SourceSpec]:
    specs = [
        SourceSpec(name=name, type="rss", url=url) for name, url in DEFAULT_RSS_FEEDS
    ]
    specs.append(SourceSpec(name="Hacker News", type="hn_algolia", url=HN_ALGOLIA_URL))
    return specs


def _fetch_single_source(
    src: SourceSpec,
    max_items_per_feed: int,
    now_ts: float,
    headers: dict[str, str],
) -> tuple[list[NewsItem], dict[str, Any], list[dict[str, Any]]]:
    """Tek bir RSS veya HN Algolia kaynağını paralel güvenli biçimde çeker."""
    local_items: list[NewsItem] = []
    local_skipped: list[dict[str, Any]] = []
    t0 = time.time()
    kept, skipped = 0, 0
    http_status: int | None = None
    error_msg: str | None = None
    local_seen: set[str] = set()

    with httpx.Client(
        timeout=HTTP_TIMEOUT_SEC, follow_redirects=True, headers=headers
    ) as http_client:
        if src.type == "rss":
            try:
                resp = http_client.get(src.url)
                http_status = resp.status_code
                resp.raise_for_status()
                feed = feedparser.parse(resp.text)

                for entry in feed.entries[:max_items_per_feed]:
                    title = strip_html(entry.get("title", ""))
                    url = (entry.get("link") or "").strip()
                    if not title or not url:
                        skipped += 1
                        continue
                    canon = normalize_url(url)
                    if canon in local_seen:
                        skipped += 1
                        local_skipped.append(
                            {
                                "source": src.name,
                                "title": title,
                                "url": url,
                                "reason": "duplicate_canonical_url",
                            }
                        )
                        continue
                    blocked = is_blocked_domain(url)
                    if blocked:
                        skipped += 1
                        local_skipped.append(
                            {
                                "source": src.name,
                                "title": title,
                                "url": url,
                                "reason": blocked,
                            }
                        )
                        continue

                    local_seen.add(canon)
                    summary = strip_html(
                        entry.get("summary", entry.get("description", ""))
                    )[:600]
                    parsed_time = entry.get("published_parsed") or entry.get(
                        "updated_parsed"
                    )
                    pub_ts = (
                        float(calendar.timegm(parsed_time)) if parsed_time else now_ts
                    )

                    local_items.append(
                        NewsItem(
                            item_id=0,
                            source_id=src.source_id,
                            source_name=src.name,
                            title=title,
                            url=url,
                            canonical_url=canon,
                            summary_raw=summary,
                            published_ts=pub_ts,
                            entities=extract_entities(f"{title} {summary[:250]}"),
                        )
                    )
                    kept += 1
            except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
                error_msg = str(e)

        elif src.type == "hn_algolia":
            try:
                resp = http_client.get(src.url)
                http_status = resp.status_code
                resp.raise_for_status()
                hits = resp.json().get("hits", [])

                for hit in hits:
                    if kept >= max_items_per_feed:
                        break
                    title = strip_html(hit.get("title", ""))
                    url = (hit.get("url") or "").strip()
                    if not title or not url:
                        skipped += 1
                        local_skipped.append(
                            {
                                "source": src.name,
                                "title": title,
                                "url": url,
                                "reason": "hn_no_external_url",
                            }
                        )
                        continue
                    canon = normalize_url(url)
                    if canon in local_seen:
                        skipped += 1
                        local_skipped.append(
                            {
                                "source": src.name,
                                "title": title,
                                "url": url,
                                "reason": "duplicate_canonical_url",
                            }
                        )
                        continue
                    blocked = is_blocked_domain(url)
                    if blocked:
                        skipped += 1
                        local_skipped.append(
                            {
                                "source": src.name,
                                "title": title,
                                "url": url,
                                "reason": blocked,
                            }
                        )
                        continue

                    local_seen.add(canon)
                    pub_ts = float(hit.get("created_at_i") or now_ts)
                    local_items.append(
                        NewsItem(
                            item_id=0,
                            source_id=src.source_id,
                            source_name=src.name,
                            title=title,
                            url=url,
                            canonical_url=canon,
                            summary_raw="",
                            published_ts=pub_ts,
                            entities=extract_entities(title),
                        )
                    )
                    kept += 1
            except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
                error_msg = str(e)
        else:
            error_msg = f"unsupported_source_type:{src.type}"

    stat = {
        "source_name": src.name,
        "source_type": src.type,
        "feed_url": src.url,
        "http_status": http_status,
        "elapsed_sec": round(time.time() - t0, 3),
        "kept": kept,
        "skipped": skipped,
        "error": error_msg,
    }
    return local_items, stat, local_skipped


def fetch_items_from_sources(
    sources: list[SourceSpec] | None = None,
    existing_canonical_urls: set[str] | None = None,
    max_items_per_feed: int = MAX_ITEMS_PER_FEED,
    prefetch_empty_summaries: bool = PREFETCH_EMPTY_SUMMARIES,
) -> tuple[list[NewsItem], dict[str, Any]]:
    """
    Verilen kaynak listesinden (RSS/Atom ve HN Algolia API) ham içerikleri paralel toplar.
    existing_canonical_urls içindeki haberler yinelenmeden elenir.
    """
    active_sources = sources if sources is not None else default_source_specs()
    items: list[NewsItem] = []
    seen_canonical: set[str] = set(existing_canonical_urls or set())
    now_ts = time.time()
    feed_stats: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    next_id = 1

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, application/json;q=0.9, */*;q=0.8",
    }
    if active_sources:
        with ThreadPoolExecutor(max_workers=min(10, len(active_sources))) as pool:
            fetched_batches = list(
                pool.map(
                    lambda s: _fetch_single_source(
                        s, max_items_per_feed, now_ts, headers
                    ),
                    active_sources,
                )
            )
        for local_items, stat, local_skipped in fetched_batches:
            skipped_items.extend(local_skipped)
            deduped_kept = 0
            deduped_skipped = stat["skipped"]
            for it in local_items:
                if it.canonical_url in seen_canonical:
                    deduped_skipped += 1
                    skipped_items.append(
                        {
                            "source": it.source_name,
                            "title": it.title,
                            "url": it.url,
                            "reason": "duplicate_canonical_url",
                        }
                    )
                    continue
                seen_canonical.add(it.canonical_url)
                it.item_id = next_id
                next_id += 1
                items.append(it)
                deduped_kept += 1
            stat["kept"] = deduped_kept
            stat["skipped"] = deduped_skipped
            feed_stats.append(stat)

    # Metin uzunluğu eşitleme: Özeti boş olan kaynakları (HN vb.) paralel ön-çekimle hızlıca eşitle
    prefetched_count = 0
    empty_items = (
        [it for it in items if not it.summary_raw] if prefetch_empty_summaries else []
    )
    if empty_items:

        def _prefetch_one(it: NewsItem) -> bool:
            with httpx.Client(
                timeout=PREFETCH_TIMEOUT_SEC, follow_redirects=True, headers=headers
            ) as prefetch_client:
                extracted, _ = fetch_article_text(it.url, prefetch_client)
                if extracted and not is_junk_content(extracted):
                    it.full_text = extracted[:3500]
                    it.fetch_status = "prefetched_ok"
                    it.summary_raw = extracted[:300]
                    it.entities.update(extract_entities(it.summary_raw))
                    return True
                return False

        with ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(_prefetch_one, empty_items))
        prefetched_count = sum(1 for ok in results if ok)

    return items, {
        "total_kept": len(items),
        "total_skipped": len(skipped_items),
        "prefetched_empty_summaries": prefetched_count,
        "feed_stats": feed_stats,
        "skipped_items": skipped_items,
    }


def fetch_all_items() -> tuple[list[NewsItem], dict[str, Any]]:
    """veris_pipeline.py ile uyumlu varsayılan kaynak toplama yardımcısı."""
    return fetch_items_from_sources()


def enrich_items_texts(
    items: list[NewsItem], max_sources: int = 4
) -> tuple[list[NewsItem], list[dict[str, Any]]]:
    """Kümedeki ilk 4 kaynağın tam metnini çeker; engelli/çöp sayfaları eler."""
    usable_items: list[NewsItem] = []
    scraping_logs: list[dict[str, Any]] = []
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, application/json;q=0.9, */*;q=0.8",
    }

    with httpx.Client(
        timeout=HTTP_TIMEOUT_SEC, follow_redirects=True, headers=headers
    ) as http_client:
        for it in items[:max_sources]:
            t0 = time.time()
            fetch_error: str | None = None
            if (
                it.fetch_status in ("prefetched_ok", "trafilatura_ok")
                and it.full_text
                and not is_junk_content(it.full_text)
            ):
                it.usable = True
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


def enrich_cluster_texts(
    cluster: EventCluster,
) -> tuple[list[NewsItem], list[dict[str, Any]]]:
    return enrich_items_texts(cluster.items, max_sources=4)
