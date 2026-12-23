"""
VERIS boru hattı sabitleri, eşikleri ve ortam konfigürasyonu.
Tüm algoritma eşikleri dondurulmuş veris_pipeline.py referansından birebir korunmuştur.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from dotenv import load_dotenv

# Çalışma kökündeki .env dosyasını yükle (varsa)
_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
if _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV)
else:
    load_dotenv()

# Varsayılan kaynaklar
DEFAULT_RSS_FEEDS: list[tuple[str, str]] = [
    ("TechCrunch AI", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    (
        "The Verge AI",
        "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    ),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
    ("Webrazzi", "https://webrazzi.com/feed/"),
    ("MIT Technology Review", "https://www.technologyreview.com/feed/"),
    ("Hugging Face Blog", "https://huggingface.co/blog/feed.xml"),
    ("VentureBeat AI", "https://venturebeat.com/category/ai/feed/"),
    ("IEEE Spectrum", "https://spectrum.ieee.org/feeds/feed.rss"),
    ("Wired AI", "https://www.wired.com/feed/tag/ai/latest/rss"),
]

HN_ALGOLIA_URL: str = (
    "https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=30"
)
HN_ALGOLIA_RECENT_URL: str = (
    "https://hn.algolia.com/api/v1/search_by_date?tags=story&numericFilters=points>50&hitsPerPage=30"
)

# Varsayılan çift dilli (TR + EN) kullanıcı odak profili
DEFAULT_USER_FOCUS_PROFILE_TR: str = (
    "Yapay zeka modelleri, yerel çalışan açık kaynak LLM'ler, "
    "bilgisayarlı görü, GPU donanımları ve yazılım geliştirme araçları."
)
DEFAULT_USER_FOCUS_PROFILE_EN: str = (
    "Artificial intelligence models, local open-source LLMs, "
    "computer vision, GPU hardware, and software development tools."
)

# Özellik anahtarları (0 yapıldığında ilgili model hiç indirilmez/yüklenmez)
ENABLE_CLUSTERING: bool = os.getenv("ENABLE_CLUSTERING", "1") == "1"
ENABLE_VERIFICATION: bool = os.getenv("ENABLE_VERIFICATION", "1") == "1"

# Model konfigürasyonu
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DIM: int = 1024
NLI_MODEL: str = os.getenv("NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "local")
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "local-no-key")
LLM_MODEL: str = os.getenv("LLM_MODEL", "Qwen3.5-4B-Unsloth-UD-Q4_K_XL-Text-128K")
DISABLE_THINKING: bool = os.getenv("DISABLE_THINKING", "1") == "1"

# Etkileşim EMA ağırlıkları (hızlı geçme = 0.0 nötr!)
INTERACTION_WEIGHTS: dict[str, float] = {
    "save": 1.0,
    "open_source": 0.6,
    "like": 0.4,
    "long_read": 0.2,
    "swipe_skip": 0.0,
    "show_less": -0.8,
}
EMA_ALPHA: float = 0.15

# Zaman aşımı ve veri toplama eşikleri
HTTP_TIMEOUT_SEC: float = 10.0
PREFETCH_TIMEOUT_SEC: float = 5.0
PREFETCH_EMPTY_SUMMARIES: bool = True
MAX_ITEMS_PER_FEED: int = 25

# Kümeleme eşikleri (Complete-Linkage + Varlık Kapısı + Zaman Bozunumu)
CLUSTER_THRESHOLD: float = 0.68
MIN_ITEM_COS_LINKAGE: float = 0.62
HIGH_COS_BYPASS_ENTITY: float = 0.82
ALPHA_SEMANTIC: float = 0.85
TIME_DECAY_LAMBDA: float = 0.015
ACTIVE_CLUSTER_WINDOW_HOURS: int = 72
INCREMENTAL_TOP_K_CANDIDATES: int = 10

# Sıralama (MMR) eşikleri
MIN_RELEVANCE_SCORE: float = 0.44
FOCUS_RATIO: float = 0.80
FOCUS_RATIO_MIN: float = 0.50
FOCUS_RATIO_MAX: float = 1.00
ROUNDUP_PENALTY: float = 0.14
SOURCE_REPEAT_PENALTY: float = 0.08
TOP_K_CARDS: int = 4

# NLI doğrulama eşikleri
NLI_TOP_K_WINDOWS: int = 5

# URL & içerik filtreleri
TRACKING_QUERY_PREFIXES: tuple[str, ...] = (
    "utm_",
    "fbclid",
    "gclid",
    "mc_",
    "ref",
    "source",
    "s",
)

BLOCKED_DOMAINS: set[str] = {
    "twitter.com",
    "x.com",
    "t.co",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "linkedin.com",
}

ROUNDUP_PATTERNS: list[str] = [
    "/podcast/",
    "installer",
    "roundup",
    "favorite things",
    "week in review",
    "best things",
    "gift guide",
]

BLOCK_PAGE_PATTERNS: list[str] = [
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

_RAW_DEVICE = os.getenv("MODEL_DEVICE", "auto").strip().lower()
if _RAW_DEVICE in ("cpu", "cuda"):
    DEVICE: str = _RAW_DEVICE if (_RAW_DEVICE == "cpu" or torch.cuda.is_available()) else "cpu"
else:
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
USER_AGENT: str = "VerisEngine/1.0 (+https://localhost)"
