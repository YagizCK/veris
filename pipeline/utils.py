"""
VERIS ortak yardımcı fonksiyonları (URL normalizasyonu, varlık/sayı çıkarımı,
metin pencereleme, embedding kodlama, makale çekme ve OpenAI SDK LLM çağrısı).
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
import numpy as np
import trafilatura
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from pipeline.config import (
    BLOCK_PAGE_PATTERNS,
    BLOCKED_DOMAINS,
    DISABLE_THINKING,
    EMBEDDING_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    ROUNDUP_PATTERNS,
    TRACKING_QUERY_PREFIXES,
)

ENTITY_STOPWORDS: Set[str] = {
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
    return {t.lower() for t in tokens if t not in ENTITY_STOPWORDS}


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
    model: SentenceTransformer,
    texts: List[str],
    is_query: bool = False,
    embedding_model_name: Optional[str] = None,
) -> np.ndarray:
    model_name = embedding_model_name or EMBEDDING_MODEL
    if "e5" in model_name.lower():
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + t for t in texts]
    return model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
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


def create_llm_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    disable_thinking: Optional[bool] = None,
    config_override: Optional[Dict[str, Any]] = None,
) -> Any:
    """Seçilen sağlayıcıya (local, google_genai, openai, anthropic, openrouter, custom) göre LLM istemcisi oluşturur."""
    from pipeline.llm import VerisLLMClient, resolve_llm_config

    override: Dict[str, Any] = dict(config_override or {})
    if provider is not None:
        override["provider"] = provider
    if model is not None:
        override["model"] = model
    if base_url is not None:
        override["base_url"] = base_url
    if api_key is not None:
        override["api_key"] = api_key
    if disable_thinking is not None:
        override["disable_thinking"] = disable_thinking

    cfg = resolve_llm_config(override)
    return VerisLLMClient(cfg)


def _clean_json_output(raw: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "{}").strip())
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def call_llm_json(
    client: Any,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    model: Optional[str] = None,
    disable_thinking: Optional[bool] = None,
) -> Tuple[str, float, bool]:
    """VerisLLMClient veya ham OpenAI istemcisiyle JSON çıktısı üretir."""
    if hasattr(client, "generate_json"):
        return client.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            model=model,
            disable_thinking=disable_thinking,
        )

    active_model = model or os.getenv("LLM_MODEL", LLM_MODEL)
    should_disable_thinking = (
        DISABLE_THINKING
        if disable_thinking is None
        else disable_thinking
    )

    request_kwargs: Dict[str, Any] = {
        "model": active_model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    t0 = time.time()
    thinking_disabled_applied = False
    if should_disable_thinking:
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
    cleaned = _clean_json_output(raw)
    return cleaned, elapsed, thinking_disabled_applied
