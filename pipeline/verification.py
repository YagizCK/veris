"""
Adım 5: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli ile Başlık + İddialar için
1-2-3 cümlelik kayan pencereler + Top-5 kanıt araması + effective_contradiction +
deterministik Regex sayı kontrolü + kaynak kanıt cümlesi (evidence_sentence) çıkarımı.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Set, Tuple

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
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, local_files_only=True
            ).to(device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name
            ).to(device)
        self.model.eval()
        self.label_map = {k: v.lower() for k, v in self.model.config.id2label.items()}

    def _nli_probs(self, premise: str, hypothesis: str) -> Dict[str, float]:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        return {self.label_map[i]: round(probs[i], 4) for i in range(len(probs))}

    def build_source_index(
        self, usable_sources: Sequence[NewsItem]
    ) -> Tuple[List[Tuple[str, str, str]], np.ndarray, Set[str]]:
        """
        Her pencere için (source_name, source_url, window_text) üçlüsünü,
        BGE-M3 pencere gömmelerini ve kaynaklardaki tüm sayıları üretir.
        """
        all_source_numbers: Set[str] = set()
        all_windows: List[Tuple[str, str, str]] = []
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

    def verify_atomic_text(
        self,
        text: str,
        all_windows: List[Tuple[str, str, str]],
        window_embs: np.ndarray,
        fallback_source: str,
        fallback_source_url: str = "",
    ) -> Dict[str, Any]:
        if all_windows:
            c_emb = encode_texts(self.embedder, [text], is_query=True)[0]
            sims = window_embs @ c_emb
            top_indices = np.argsort(sims)[::-1][:NLI_TOP_K_WINDOWS]
        else:
            sims = np.array([])
            top_indices = []

        candidates_debug: List[Dict[str, Any]] = []
        best_entail = 0.0
        contra_on_best = 0.0
        max_contra_all = 0.0
        matched_source = fallback_source
        matched_source_url = fallback_source_url
        best_evidence_text = ""

        for idx in top_indices:
            i = int(idx)
            src_name, src_url, premise = all_windows[i]
            probs = self._nli_probs(premise, text)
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

    def verify_facts(
        self, facts: FactSynthesis, usable_sources: Sequence[NewsItem]
    ) -> Dict[str, Any]:
        t0 = time.time()
        all_windows, window_embs, all_source_numbers = self.build_source_index(
            usable_sources
        )
        fallback_src = usable_sources[0].source_name
        fallback_url = usable_sources[0].url

        # 1) Başlık doğrulaması
        hl_res = self.verify_atomic_text(
            facts.headline, all_windows, window_embs, fallback_src, fallback_url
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
            "matched_source_url": hl_res["matched_source_url"],
            "best_evidence_text": hl_res["best_evidence_text"],
            "entailment": hl_res["best_entailment"],
            "effective_contradiction": hl_res["effective_contradiction"],
            "unverified_numbers": hl_missing_nums,
            "supported": hl_supported,
        }

        # 2) İddia doğrulamaları
        claim_reports: List[Dict[str, Any]] = []
        entail_scores: List[float] = []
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
                self.verify_atomic_text(
                    part, all_windows, window_embs, fallback_src, fallback_url
                )
                for part in sub_parts
            ]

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
