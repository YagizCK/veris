"""
VERIS Bağımsız Sentetik Halüsinasyon Değerlendirme Aracı (`eval/run_eval.py`).

Kullanım örnekleri:
  python -m eval.run_eval --from-db
  python -m eval.run_eval --from-json eval_samples.json
  python -m eval.run_eval --live --top-k 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pipeline.clustering import cluster_items
from pipeline.config import (
    DEFAULT_USER_FOCUS_PROFILE_EN,
    DEFAULT_USER_FOCUS_PROFILE_TR,
    TOP_K_CARDS,
)
from pipeline.ingestion import enrich_cluster_texts, fetch_all_items
from pipeline.models_cache import get_embedder, get_verifier
from pipeline.ranking import build_user_profile_vector, rank_clusters_mmr
from pipeline.schemas import ClaimItem, FactSynthesis, NewsItem
from pipeline.synthesis import repair_failed_synthesis, synthesize_facts
from pipeline.utils import create_llm_client, extract_numbers
from pipeline.verification import TrustVerifier


def corrupt_claim_text(text: str) -> tuple[str, str] | None:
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
    verifier: TrustVerifier,
    eval_samples: Sequence[tuple[FactSynthesis, Sequence[NewsItem]]],
) -> dict[str, Any]:
    """
    True (orijinal) ve False (kasıtlı bozulmuş) iddialar üzerinde
    halüsinasyon yakalama Precision / Recall / F1 hesaplar.
    Pozitif sınıf = HALÜSİNASYON (supported == False).
    """
    tp = fp = tn = fn = 0
    details: list[dict[str, Any]] = []

    for facts, sources in eval_samples:
        if not sources:
            continue
        all_windows, window_embs, all_source_numbers = verifier.build_source_index(
            sources
        )
        fallback_src = sources[0].source_name
        fallback_url = sources[0].url

        for cl in facts.claims:
            # Gerçek iddia (beklenen: supported=True -> halüsinasyon değil)
            r_true = verifier.verify_atomic_text(
                cl.text, all_windows, window_embs, fallback_src, fallback_url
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
                    bad_text, all_windows, window_embs, fallback_src, fallback_url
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
                        "original_text": cl.text,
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
        "sample_clusters": len(eval_samples),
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


def load_samples_from_json(json_path: Path) -> list[tuple[FactSynthesis, list[NewsItem]]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    samples: list[tuple[FactSynthesis, list[NewsItem]]] = []

    for card in payload.get("cards", []):
        summary = card.get("card_summary")
        scraping = card.get("step_4_scraping", [])
        if not summary or not scraping:
            continue

        claims = [
            ClaimItem(text=c["text"], source_idx=idx)
            for idx, c in enumerate(summary.get("claims_with_evidence", []))
        ]
        if not claims:
            continue

        facts = FactSynthesis(headline=summary["headline"], claims=claims)
        sources = [
            NewsItem(
                item_id=s.get("item_id", i + 1),
                source_name=s["source_name"],
                title=s["title"],
                url=s["url"],
                canonical_url=s["url"],
                summary_raw="",
                published_ts=0.0,
                full_text=s.get("extracted_text", ""),
                usable=s.get("usable", True),
            )
            for i, s in enumerate(scraping)
            if s.get("usable", True) and s.get("extracted_text")
        ]
        if sources:
            samples.append((facts, sources))
    return samples


async def load_samples_from_db(limit: int = 20) -> list[tuple[FactSynthesis, list[NewsItem]]]:
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from backend.database import AsyncSessionLocal
    from backend.models import EventClusterModel, RawItemModel

    samples: list[tuple[FactSynthesis, list[NewsItem]]] = []
    async with AsyncSessionLocal() as session:
        stmt = (
            select(EventClusterModel)
            .where(EventClusterModel.headline.is_not(None))
            .options(
                selectinload(EventClusterModel.claims),
                selectinload(EventClusterModel.raw_items).selectinload(
                    RawItemModel.source
                ),
            )
            .order_by(EventClusterModel.latest_at.desc())
            .limit(limit)
        )
        rows = (await session.execute(stmt)).scalars().all()
        for cl in rows:
            if not cl.claims or not cl.raw_items:
                continue
            claims = [
                ClaimItem(text=c.claim_text, source_idx=0)
                for c in sorted(cl.claims, key=lambda x: x.position)
            ]
            facts = FactSynthesis(headline=cl.headline or "", claims=claims)
            sources = [
                NewsItem(
                    item_id=it.id,
                    source_name=it.source.name if it.source else "Source",
                    title=it.title,
                    url=it.url,
                    canonical_url=it.canonical_url,
                    summary_raw=it.summary_raw or "",
                    published_ts=it.published_at.timestamp(),
                    full_text=it.full_text or it.summary_raw or "",
                )
                for it in cl.raw_items
                if (it.full_text or it.summary_raw)
            ]
            if sources:
                samples.append((facts, sources))
    return samples


def build_live_samples(top_k: int = TOP_K_CARDS) -> list[tuple[FactSynthesis, list[NewsItem]]]:
    embedder = get_embedder()
    verifier = get_verifier()
    llm_client = create_llm_client()

    items, _ = fetch_all_items()
    clusters, _ = cluster_items(items, embedder)
    user_vec = build_user_profile_vector(
        embedder, [DEFAULT_USER_FOCUS_PROFILE_TR, DEFAULT_USER_FOCUS_PROFILE_EN]
    )
    selected, _ = rank_clusters_mmr(clusters, user_vec, top_k=top_k)

    samples: list[tuple[FactSynthesis, list[NewsItem]]] = []
    for cl in selected:
        usable_sources, _ = enrich_cluster_texts(cl)
        if not usable_sources:
            continue
        facts, _ = synthesize_facts(llm_client, usable_sources)
        initial_verif = verifier.verify_facts(facts, usable_sources)
        needs_repair = not initial_verif["headline_check"]["supported"] or any(
            not c["supported"] for c in initial_verif["claims"]
        )
        if needs_repair:
            facts, _ = repair_failed_synthesis(
                llm_client, usable_sources, facts, initial_verif
            )
        samples.append((facts, usable_sources))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VERIS bağımsız sentetik halüsinasyon değerlendirme scripti"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--from-json",
        type=Path,
        help="Önceden kaydedilmiş veris_output_debug.json dosyasından değerlendir",
    )
    mode.add_argument(
        "--from-db",
        action="store_true",
        help="PostgreSQL veritabanındaki doğrulanmış kümeler üzerinden değerlendir",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Canlı kaynaklardan haber toplayıp sentezleyerek değerlendir",
    )
    parser.add_argument("--top-k", type=int, default=TOP_K_CARDS)
    parser.add_argument("--db-limit", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.from_json:
        samples = load_samples_from_json(args.from_json)
    elif args.from_db:
        samples = asyncio.run(load_samples_from_db(limit=args.db_limit))
    else:
        samples = build_live_samples(top_k=args.top_k)

    if not samples:
        print("[UYARI] Değerlendirilecek doğrulanmış kart bulunamadı.")
        sys.exit(1)

    verifier = get_verifier()
    report = run_synthetic_hallucination_eval(verifier, samples)

    latest_path = args.output or (Path(__file__).resolve().parent / "latest_eval.json")
    counts = report["counts"]
    summary_payload = {
        "precision": report["hallucination_precision"],
        "recall": report["hallucination_recall"],
        "f1": report["hallucination_f1"],
        "tp": counts["TP_caught_hallucination"],
        "fp": counts["FP_false_alarm"],
        "tn": counts["TN_true_accepted"],
        "fn": counts["FN_missed_hallucination"],
        "samples_count": report["sample_clusters"],
    }
    try:
        latest_path.write_text(
            json.dumps(
                report if args.output else summary_payload,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Rapor kaydedildi: {latest_path}")
    except OSError as e:
        print(f"[UYARI] Rapor kaydedilemedi: {e}")

    try:
        import os
        import redis as sync_redis

        r_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        rc = sync_redis.from_url(r_url, socket_connect_timeout=1.5, socket_timeout=1.5)
        rc.set("veris:eval:latest", json.dumps(summary_payload, ensure_ascii=False))
        rc.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
