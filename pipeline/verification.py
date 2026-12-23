"""
Adım 5: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli ile Başlık + İddialar için
1-2-3 cümlelik kayan pencereler + Top-5 kanıt araması + effective_contradiction +
deterministik Regex sayı kontrolü + kaynak kanıt cümlesi (evidence_sentence) çıkarımı.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from pipeline.config import DEVICE, NLI_MODEL, NLI_TOP_K_WINDOWS
from pipeline.schemas import FactSynthesis, NewsItem
from pipeline.utils import build_nli_windows, encode_texts, extract_numbers


class TrustVerifier:
    def __init__(
        self,
        embedder: SentenceTransformer,
        model_name: str = NLI_MODEL,
        device: str = DEVICE,
    ):
        self.embedder = embedder
        self.model_name = model_name
        self.device = device
        dtype = torch.float16 if device == "cuda" else None
        load_kwargs = {"dtype": dtype} if dtype is not None else {}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, local_files_only=True, **load_kwargs
            ).to(device)
        except (OSError, ValueError, RuntimeError):
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, **load_kwargs
            ).to(device)
        self.model.eval()
        self.label_map = {k: v.lower() for k, v in self.model.config.id2label.items()}

    def _nli_probs_batch(
        self, pairs: Sequence[tuple[str, str]], batch_size: int = 32
    ) -> list[dict[str, float]]:
        """Toplu (batched) NLI çıkarımı: tekil forward pass yerine GPU/CPU verimini maksimize eder."""
        if not pairs:
            return []
        results: list[dict[str, float]] = []
        use_amp = self.device == "cuda"
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            premises = [p for p, _ in chunk]
            hypotheses = [h for _, h in chunk]
            inputs = self.tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            with torch.inference_mode():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self.model(**inputs).logits
                else:
                    logits = self.model(**inputs).logits
                probs_batch = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            for probs in probs_batch:
                results.append(
                    {self.label_map[i]: round(probs[i], 4) for i in range(len(probs))}
                )
        return results

    def _nli_probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        return self._nli_probs_batch([(premise, hypothesis)])[0]

    def build_source_index(
        self, usable_sources: Sequence[NewsItem]
    ) -> tuple[list[tuple[str, str, str]], np.ndarray, set[str]]:
        """
        Her pencere için (source_name, source_url, window_text) üçlüsünü,
        BGE-M3 pencere gömmelerini ve kaynaklardaki tüm sayıları üretir.
        """
        all_source_numbers: set[str] = set()
        all_windows: list[tuple[str, str, str]] = []
        for s in usable_sources:
            body = s.full_text or s.summary_raw or ""
            all_source_numbers |= extract_numbers(f"{s.title}. {body}")
            for win in build_nli_windows(s.title, body):
                all_windows.append((s.source_name, s.url, win))
        window_texts = [w[2] for w in all_windows]
        window_embs = (
            encode_texts(self.embedder, window_texts, is_query=False)
            if window_texts
            else np.zeros((0, 1))
        )
        return all_windows, window_embs, all_source_numbers

    def _score_atomic_from_probs(
        self,
        text: str,
        all_windows: list[tuple[str, str, str]],
        sims: np.ndarray,
        top_indices: Sequence[int],
        probs_list: Sequence[dict[str, float]],
        fallback_source: str,
        fallback_source_url: str = "",
    ) -> dict[str, Any]:
        candidates_debug: list[dict[str, Any]] = []
        best_entail = 0.0
        contra_on_best = 0.0
        max_contra_all = 0.0
        matched_source = fallback_source
        matched_source_url = fallback_source_url
        best_evidence_text = ""

        for idx, probs in zip(top_indices, probs_list, strict=True):
            i = int(idx)
            src_name, src_url, premise = all_windows[i]
            entail = probs.get("entailment", 0.0)
            contra = probs.get("contradiction", 0.0)
            max_contra_all = max(max_contra_all, contra)

            if entail > best_entail:
                best_entail = entail
                contra_on_best = contra
                matched_source = src_name
                matched_source_url = src_url
                best_evidence_text = premise

            candidates_debug.append(
                {
                    "window_index": i,
                    "source_name": src_name,
                    "source_url": src_url,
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
            "matched_source_url": matched_source_url,
            "best_evidence_text": best_evidence_text,
            "best_entailment": round(best_entail, 4),
            "contra_on_best": round(contra_on_best, 4),
            "max_contra_all_windows": round(max_contra_all, 4),
            "effective_contradiction": round(effective_contra, 4),
            "top_evidence_windows": candidates_debug,
        }

    def verify_atomic_text(
        self,
        text: str,
        all_windows: list[tuple[str, str, str]],
        window_embs: np.ndarray,
        fallback_source: str,
        fallback_source_url: str = "",
    ) -> dict[str, Any]:
        if all_windows:
            c_emb = encode_texts(self.embedder, [text], is_query=True)[0]
            sims = window_embs @ c_emb
            top_indices = [int(i) for i in np.argsort(sims)[::-1][:NLI_TOP_K_WINDOWS]]
            pairs = [(all_windows[i][2], text) for i in top_indices]
            probs_list = self._nli_probs_batch(pairs)
        else:
            sims = np.array([])
            top_indices = []
            probs_list = []

        return self._score_atomic_from_probs(
            text=text,
            all_windows=all_windows,
            sims=sims,
            top_indices=top_indices,
            probs_list=probs_list,
            fallback_source=fallback_source,
            fallback_source_url=fallback_source_url,
        )

    def verify_facts(
        self,
        facts: FactSynthesis,
        usable_sources: Sequence[NewsItem],
        source_index: tuple[list[tuple[str, str, str]], np.ndarray, set[str]]
        | None = None,
        previous_verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        all_windows, window_embs, all_source_numbers = (
            source_index
            if source_index is not None
            else self.build_source_index(usable_sources)
        )
        fallback_src = usable_sources[0].source_name
        fallback_url = usable_sources[0].url

        # Önceki doğrulamadan birebir değişmeyen başlık/alt-iddia sonuçlarını yeniden kullan
        cached_atomics: dict[str, dict[str, Any]] = {}
        if previous_verification:
            prev_hl = previous_verification.get("headline_check") or {}
            if prev_hl.get("text") and "entailment" in prev_hl:
                cached_atomics[prev_hl["text"]] = {
                    "sub_text": prev_hl["text"],
                    "matched_source": prev_hl.get("matched_source", fallback_src),
                    "matched_source_url": prev_hl.get(
                        "matched_source_url", fallback_url
                    ),
                    "best_evidence_text": prev_hl.get("best_evidence_text", ""),
                    "best_entailment": prev_hl["entailment"],
                    "effective_contradiction": prev_hl.get(
                        "effective_contradiction", 0.0
                    ),
                }
            for prev_claim in previous_verification.get("claims") or []:
                for sub in prev_claim.get("sub_claim_checks") or []:
                    if sub.get("sub_text"):
                        cached_atomics[sub["sub_text"]] = sub

        # Yalnızca yeni/değişmiş başlık ve alt-iddiaları TEK toplu embedding + NLI batch'iyle doğrula
        claim_sub_parts_list: list[list[str]] = []
        atomic_texts: list[str] = [facts.headline]
        for claim in facts.claims:
            sub_parts = [
                p.strip() for p in claim.text.split(";") if len(p.strip()) >= 15
            ]
            if not sub_parts:
                sub_parts = [claim.text]
            claim_sub_parts_list.append(sub_parts)
            atomic_texts.extend(sub_parts)

        uncached_texts: list[str] = []
        seen_uncached: set[str] = set()
        for t in atomic_texts:
            if t not in cached_atomics and t not in seen_uncached:
                seen_uncached.add(t)
                uncached_texts.append(t)

        fresh_by_text: dict[str, dict[str, Any]] = {}
        if all_windows and uncached_texts:
            q_embs = encode_texts(self.embedder, uncached_texts, is_query=True)
            sims_matrix = window_embs @ q_embs.T  # shape: (n_windows, n_atomics)
            all_pairs: list[tuple[str, str]] = []
            per_atomic_meta: list[tuple[str, np.ndarray, list[int], int, int]] = []
            for a_idx, text in enumerate(uncached_texts):
                sims = sims_matrix[:, a_idx]
                top_indices = [
                    int(i) for i in np.argsort(sims)[::-1][:NLI_TOP_K_WINDOWS]
                ]
                start = len(all_pairs)
                for wi in top_indices:
                    all_pairs.append((all_windows[wi][2], text))
                end = len(all_pairs)
                per_atomic_meta.append((text, sims, top_indices, start, end))

            all_probs = self._nli_probs_batch(all_pairs)
            for text, sims, top_indices, start, end in per_atomic_meta:
                fresh_by_text[text] = self._score_atomic_from_probs(
                    text=text,
                    all_windows=all_windows,
                    sims=sims,
                    top_indices=top_indices,
                    probs_list=all_probs[start:end],
                    fallback_source=fallback_src,
                    fallback_source_url=fallback_url,
                )
        elif uncached_texts:
            for text in uncached_texts:
                fresh_by_text[text] = self._score_atomic_from_probs(
                    text=text,
                    all_windows=all_windows,
                    sims=np.array([]),
                    top_indices=[],
                    probs_list=[],
                    fallback_source=fallback_src,
                    fallback_source_url=fallback_url,
                )

        atomic_results: list[dict[str, Any]] = [
            cached_atomics[t] if t in cached_atomics else fresh_by_text[t]
            for t in atomic_texts
        ]

        # 1) Başlık doğrulaması
        hl_res = atomic_results[0]
        hl_missing_nums = sorted(extract_numbers(facts.headline) - all_source_numbers)
        hl_supported = (
            hl_res["best_entailment"] >= 0.45
            and hl_res["effective_contradiction"] < 0.35
            and not hl_missing_nums
        )
        headline_check = {
            "text": facts.headline,
            "matched_source": hl_res["matched_source"],
            "matched_source_url": hl_res["matched_source_url"],
            "best_evidence_text": hl_res["best_evidence_text"],
            "entailment": hl_res["best_entailment"],
            "effective_contradiction": hl_res["effective_contradiction"],
            "unverified_numbers": hl_missing_nums,
            "supported": hl_supported,
        }

        # 2) İddia doğrulamaları
        claim_reports: list[dict[str, Any]] = []
        entail_scores: list[float] = []
        supported_count = 0
        max_effective_contra = hl_res["effective_contradiction"]
        total_missing_nums = len(hl_missing_nums)

        cursor = 1
        for claim, sub_parts in zip(facts.claims, claim_sub_parts_list, strict=True):
            sub_results = atomic_results[cursor : cursor + len(sub_parts)]
            cursor += len(sub_parts)

            avg_sub_entail = float(np.mean([r["best_entailment"] for r in sub_results]))
            claim_eff_contra = max(r["effective_contradiction"] for r in sub_results)
            matched_source = sub_results[0]["matched_source"]
            matched_source_url = sub_results[0]["matched_source_url"]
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
                    "matched_source_url": matched_source_url,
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
