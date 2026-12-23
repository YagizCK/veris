"""VERIS çekirdek kuralları için hızlı, ağ/GPU gerektirmeyen birim testleri."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from pipeline import llm, verification
from pipeline.clustering import evaluate_cluster_candidate
from pipeline.config import DEFAULT_RSS_FEEDS, INTERACTION_WEIGHTS
from pipeline.ranking import (
    apply_interaction_ema,
    expand_profile_texts,
    rank_clusters_mmr,
)
from pipeline.schemas import ClaimItem, EventCluster, FactSynthesis, NewsItem
from pipeline.synthesis import looks_english_headline
from pipeline.utils import extract_numbers, is_blocked_domain, normalize_url


def test_default_rss_feeds_balanced_and_unique() -> None:
    assert len(DEFAULT_RSS_FEEDS) == 30
    urls = [url for _, url in DEFAULT_RSS_FEEDS]
    assert len(set(urls)) == len(urls)


def test_normalize_url_strips_tracking_and_www() -> None:
    url = "https://www.example.com/news/ai/?utm_source=x&fbclid=123&id=42#section"
    assert normalize_url(url) == "https://example.com/news/ai?id=42"


def test_is_blocked_domain_blocks_social_and_store_product_pages() -> None:
    assert is_blocked_domain("https://x.com/user/status/1") is not None
    assert is_blocked_domain("https://shop.boox.com/products/picco") is not None
    assert is_blocked_domain("https://techcrunch.com/2026/12/ai-release") is None


def test_cluster_entity_gate_and_high_cos_bypass() -> None:
    now = time.time()
    v1 = np.array([1.0, 0.0], dtype=np.float32)
    # Benzerlik 0.75: ortak varlık yoksa reddedilmeli
    v_mid = np.array([0.75, float(np.sqrt(1 - 0.75**2))], dtype=np.float32)
    assert (
        evaluate_cluster_candidate(v_mid, {"openai"}, now, v1, {"meta"}, now, [v1])
        is None
    )
    # Ortak varlık varsa kabul edilmeli
    assert (
        evaluate_cluster_candidate(v_mid, {"openai"}, now, v1, {"openai"}, now, [v1])
        is not None
    )
    # Benzerlik >= 0.82 ise ortak varlık olmasa da kapı geçilmeli
    v_high = np.array([0.90, float(np.sqrt(1 - 0.90**2))], dtype=np.float32)
    assert (
        evaluate_cluster_candidate(v_high, {"openai"}, now, v1, {"other"}, now, [v1])
        is not None
    )


def test_ema_swipe_skip_is_neutral_and_save_moves_toward_item() -> None:
    assert INTERACTION_WEIGHTS["swipe_skip"] == 0.0
    user_vec = np.array([1.0, 0.0], dtype=np.float32)
    card_vec = np.array([0.0, 1.0], dtype=np.float32)

    unchanged = apply_interaction_ema(user_vec, card_vec, action="swipe_skip")
    assert np.allclose(unchanged, user_vec)

    saved = apply_interaction_ema(user_vec, card_vec, action="save")
    assert float(saved[1]) > 0.0

    less = apply_interaction_ema(user_vec, card_vec, action="show_less")
    assert float(less[1]) < 0.0


def test_extract_numbers_normalizes_decimal_separator() -> None:
    nums = extract_numbers("Gecikme %38 düştü ve verim 2,4 katına çıktı.")
    assert "38" in nums
    assert "2.4" in nums


def test_looks_english_headline_detector() -> None:
    assert looks_english_headline("Meta Muses can now talk to each other") is True
    assert (
        looks_english_headline("New samples for Microsoft Palladium 23 years") is True
    )
    assert (
        looks_english_headline(
            "Anthropic, Claude Opus 5.6 ve Sonnet 5.6 modellerini tanıttı"
        )
        is False
    )


def test_llm_retry_policy_all_providers() -> None:
    class FakeErr(Exception):
        def __init__(
            self,
            msg: str,
            status_code: int | None = None,
            headers: dict[str, str] | None = None,
        ):
            super().__init__(msg)
            self.status_code = status_code
            self.response = SimpleNamespace(headers=headers or {})

    # Google retryDelay + daily quota veto
    e_g_rpm = FakeErr("429 RESOURCE_EXHAUSTED. Please retry in 43.5s.", 429)
    assert llm._is_transient_llm_error(e_g_rpm) is True
    assert abs((llm._extract_retry_after_seconds(e_g_rpm) or 0) - 43.5) < 0.01

    e_g_rpd = FakeErr("429 RESOURCE_EXHAUSTED RequestsPerDay exceeded", 429)
    assert llm._is_transient_llm_error(e_g_rpd) is False

    # OpenAI retry-after-ms + reset-requests + insufficient_quota
    e_oai = FakeErr("429", 429, {"retry-after-ms": "2500"})
    assert abs((llm._extract_retry_after_seconds(e_oai) or 0) - 2.5) < 0.01
    e_oai_reset = FakeErr("429", 429, {"x-ratelimit-reset-requests": "1m15s"})
    assert abs((llm._extract_retry_after_seconds(e_oai_reset) or 0) - 75.0) < 0.01
    assert llm._is_transient_llm_error(FakeErr("429 insufficient_quota", 429)) is False

    # Anthropic 529 + x-should-retry veto
    assert (
        llm._is_transient_llm_error(
            FakeErr("529 overloaded_error", 529, {"retry-after": "12"})
        )
        is True
    )
    assert (
        llm._is_transient_llm_error(
            FakeErr("429 ramp limit", 429, {"x-should-retry": "false"})
        )
        is False
    )

    # OpenRouter ms epoch + free-models-per-day + 402
    future_ms = str(int((time.time() + 18.0) * 1000))
    ra = llm._extract_retry_after_seconds(
        FakeErr("429", 429, {"X-RateLimit-Reset": future_ms})
    )
    assert ra is not None and 16.0 <= ra <= 19.0
    assert llm._is_transient_llm_error(FakeErr("free-models-per-day", 429)) is False
    assert llm._is_transient_llm_error(FakeErr("Insufficient credits", 402)) is False


def test_verify_facts_reuses_unchanged_results(monkeypatch) -> None:
    calls: list[str] = []

    def fake_encode(_embedder, texts, is_query=False):
        calls.extend(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(verification, "encode_texts", fake_encode)

    tv = verification.TrustVerifier.__new__(verification.TrustVerifier)
    tv.embedder = None
    tv._nli_probs_batch = lambda pairs: [
        {"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08} for _ in pairs
    ]

    src = [
        NewsItem(
            item_id=1,
            source_name="Test",
            title="Test başlık",
            url="https://example.com/a",
            canonical_url="https://example.com/a",
            summary_raw="Özet metni burada yer alıyor.",
            published_ts=0.0,
            full_text="Model 42 puan aldı. Sistem hızlı çalışıyor ve kararlı.",
        )
    ]
    idx = (
        [
            (
                "Test",
                "https://example.com/a",
                "Model 42 puan aldı. Sistem hızlı çalışıyor.",
            )
        ],
        np.ones((1, 2), dtype=np.float32),
        {"42"},
    )
    facts1 = FactSynthesis(
        headline="Test başlık",
        claims=[
            ClaimItem(text="Model 42 puan aldı.", source_idx=0),
            ClaimItem(text="İlk yanlış iddia.", source_idx=0),
        ],
    )
    first = tv.verify_facts(facts1, src, source_index=idx)
    calls.clear()

    facts2 = FactSynthesis(
        headline="Test başlık",
        claims=[
            ClaimItem(text="Model 42 puan aldı.", source_idx=0),
            ClaimItem(text="Sistem hızlı çalışıyor ve kararlı.", source_idx=0),
        ],
    )
    second = tv.verify_facts(facts2, src, source_index=idx, previous_verification=first)
    assert calls == ["Sistem hızlı çalışıyor ve kararlı."]
    assert second["claims"][0]["entailment"] == 0.9
    assert second["headline_check"]["supported"] is True


def test_rank_clusters_mmr_does_not_pad_irrelevant_cards() -> None:
    now = time.time()
    user_vec = np.array([1.0, 0.0], dtype=np.float32)
    relevant = EventCluster(
        cluster_id=1,
        items=[],
        centroid=np.array([0.8, 0.6], dtype=np.float32),
        entities=set(),
        latest_ts=now,
    )
    irrelevant = EventCluster(
        cluster_id=2,
        items=[],
        centroid=np.array([0.1, 0.995], dtype=np.float32),
        entities=set(),
        latest_ts=now,
    )
    selected, meta = rank_clusters_mmr([relevant, irrelevant], user_vec, top_k=50)
    assert [c.cluster_id for c in selected] == [1]
    assert meta["filtered_out_count"] == 1

    # Hiçbir kart eşiği geçmezse fallback ile alakasız kart döndürülmemeli
    none_selected, none_meta = rank_clusters_mmr([irrelevant], user_vec, top_k=50)
    assert none_selected == []
    assert none_meta["filtered_out_count"] == 1


def test_expand_profile_texts_bilingual_and_alias() -> None:
    tr_en = expand_profile_texts("Oyun")
    assert len(tr_en) == 2
    assert "Video oyunları" in tr_en[0]
    assert "Video games" in tr_en[1]

    mixed = expand_profile_texts("Video Oyunları & E-Spor. retro konsollar")
    assert len(mixed) == 2
    assert "retro konsollar" in mixed[0]
    assert "retro konsollar" in mixed[1]

    assert expand_profile_texts("özel ilgi alanı") == ["özel ilgi alanı"]
