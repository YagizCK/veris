"""
BGE-M3 embedding ve mDeBERTa NLI modelleri için süreç içi (process-level)
thread-safe tekil önbellek (singleton).
"""

from __future__ import annotations

import threading
from typing import Optional

from sentence_transformers import SentenceTransformer

from pipeline.config import DEVICE, EMBEDDING_MODEL, NLI_MODEL
from pipeline.verification import TrustVerifier

_lock = threading.RLock()
_embedder: Optional[SentenceTransformer] = None
_verifier: Optional[TrustVerifier] = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                try:
                    _embedder = SentenceTransformer(
                        EMBEDDING_MODEL, device=DEVICE, local_files_only=True
                    )
                except Exception:
                    _embedder = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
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
    return _verifier
