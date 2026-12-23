"""
BGE-M3 embedding ve mDeBERTa NLI modelleri için süreç içi (process-level)
thread-safe tekil önbellek (singleton).
"""

from __future__ import annotations

import logging
import threading

import torch
from sentence_transformers import SentenceTransformer

from pipeline.config import DEVICE, EMBEDDING_MODEL, NLI_MODEL
from pipeline.verification import TrustVerifier

logger = logging.getLogger("veris.models_cache")

_lock = threading.RLock()
_embedder: SentenceTransformer | None = None
_verifier: TrustVerifier | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                model_kwargs = (
                    {"dtype": torch.float16} if DEVICE == "cuda" else {}
                )
                try:
                    _embedder = SentenceTransformer(
                        EMBEDDING_MODEL,
                        device=DEVICE,
                        local_files_only=True,
                        model_kwargs=model_kwargs,
                    )
                except (OSError, ValueError, RuntimeError):
                    _embedder = SentenceTransformer(
                        EMBEDDING_MODEL,
                        device=DEVICE,
                        model_kwargs=model_kwargs,
                    )
                logger.info(
                    "Embedding modeli yüklendi: %s (device=%s)",
                    EMBEDDING_MODEL,
                    DEVICE,
                )
    return _embedder


def get_verifier() -> TrustVerifier:
    global _verifier
    if _verifier is None:
        with _lock:
            if _verifier is None:
                embedder = get_embedder()
                _verifier = TrustVerifier(
                    embedder=embedder, model_name=NLI_MODEL, device=DEVICE
                )
                logger.info(
                    "NLI doğrulama modeli yüklendi: %s (device=%s)",
                    NLI_MODEL,
                    DEVICE,
                )
    return _verifier
