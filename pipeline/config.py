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

# Varsayılan dengeli kaynaklar: 15 kategori × 2 doğrulanmış RSS = 30 RSS (+ 2 HN Algolia = 32 kaynak)
# 5 ana eksen × 3 kategori: Dünya & Ekonomi, Yaşam & Doğa, Kültür & Eğlence, Bilgi & Keşif, Teknoloji & Bilim
DEFAULT_RSS_FEEDS: list[tuple[str, str]] = [
    # Dünya & Gündem
    ("BBC Türkçe", "https://feeds.bbci.co.uk/turkce/rss.xml"),
    ("DW Türkçe", "https://rss.dw.com/xml/rss-tur-all"),
    # Ekonomi & Finans
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    (
        "CNBC Top News",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    ),
    # Girişim & İş Dünyası
    ("Webrazzi", "https://webrazzi.com/feed/"),
    ("Fast Company", "https://www.fastcompany.com/latest/rss"),
    # Sağlık & Yaşam
    ("BBC Health", "https://feeds.bbci.co.uk/news/health/rss.xml"),
    ("ScienceDaily Health", "https://www.sciencedaily.com/rss/health_medicine.xml"),
    # İklim & Enerji
    ("The Guardian Environment", "https://www.theguardian.com/uk/environment/rss"),
    ("Carbon Brief", "https://www.carbonbrief.org/feed/"),
    # Spor
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/rss.xml"),
    ("ESPN", "https://www.espn.com/espn/rss/news"),
    # Kültür & Sanat
    (
        "BBC Entertainment & Arts",
        "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
    ),
    ("Open Culture", "https://www.openculture.com/feed"),
    # Sinema & Dizi
    ("Variety", "https://variety.com/feed/"),
    ("IndieWire", "https://www.indiewire.com/feed/"),
    # Oyun
    ("IGN", "https://feeds.feedburner.com/ign/all"),
    ("Eurogamer", "https://www.eurogamer.net/feed"),
    # Tarih & Toplum
    ("Smithsonian History", "https://www.smithsonianmag.com/rss/history/"),
    ("Aeon", "https://aeon.co/feed.rss"),
    # Eğitim & Kariyer
    ("BBC Education", "https://feeds.bbci.co.uk/news/education/rss.xml"),
    ("The Conversation", "https://theconversation.com/global/home-page.atom"),
    # Seyahat & Coğrafya
    ("The Guardian Travel", "https://www.theguardian.com/uk/travel/rss"),
    ("Atlas Obscura", "https://www.atlasobscura.com/feeds/latest"),
    # Yapay Zekâ & Teknoloji
    ("TechCrunch AI", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    (
        "The Verge AI",
        "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
    ),
    # Yazılım & Siber Güvenlik
    ("GitHub Blog", "https://blog.github.com/feed/"),
    ("BleepingComputer", "https://www.bleepingcomputer.com/feed/"),
    # Bilim & Uzay
    ("Space.com", "https://www.space.com/feeds.xml"),
    ("Evrim Ağacı", "https://evrimagaci.org/rss.xml"),
]

HN_ALGOLIA_URL: str = (
    "https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=30"
)
HN_ALGOLIA_RECENT_URL: str = "https://hn.algolia.com/api/v1/search_by_date?tags=story&numericFilters=points>50&hitsPerPage=30"

# Varsayılan çift dilli (TR + EN) kullanıcı odak profili
DEFAULT_USER_FOCUS_PROFILE_TR: str = (
    "Dünya gündemi, ekonomi, bilim ve uzay, sağlık, iklim ve enerji, "
    "kültür-sanat, tarih, eğitim ve teknoloji."
)
DEFAULT_USER_FOCUS_PROFILE_EN: str = (
    "World news, economy, science and space, health, climate and energy, "
    "culture and arts, history, education, and technology."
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
MAX_ITEMS_PER_FEED: int = 10

# Kümeleme eşikleri (Complete-Linkage + Varlık Kapısı + Zaman Bozunumu)
CLUSTER_THRESHOLD: float = 0.68
MIN_ITEM_COS_LINKAGE: float = 0.62
HIGH_COS_BYPASS_ENTITY: float = 0.82
ALPHA_SEMANTIC: float = 0.85
TIME_DECAY_LAMBDA: float = 0.015
ACTIVE_CLUSTER_WINDOW_HOURS: int = 72
INCREMENTAL_TOP_K_CANDIDATES: int = 10

# Kategori bazlı çift dilli (TR + EN) profil genişletmeleri (kısa/belirsiz etiketler için)
CATEGORY_EMBEDDING_EXPANSIONS: dict[str, tuple[str, str]] = {
    "Dünya & Gündem": (
        "Dünya gündemi, uluslararası ilişkiler, diplomasi, küresel gelişmeler, siyaset",
        "World news, international relations, diplomacy, global affairs, politics",
    ),
    "Ekonomi & Finans": (
        "Ekonomi, finans, enflasyon, faiz, merkez bankası, borsa, piyasalar",
        "Economy, finance, inflation, interest rates, central banks, stock market",
    ),
    "Girişim & İş Dünyası": (
        "Girişimcilik, startup, yatırım, şirket haberleri, iş dünyası, teknoloji girişimleri",
        "Startups, entrepreneurship, venture capital, business news, companies",
    ),
    "Sağlık & Yaşam": (
        "Sağlık, tıp, hastalıklar, tedavi, beslenme, ruh sağlığı, klinik araştırmalar, halk sağlığı",
        "Health, medicine, medical research, clinical trials, nutrition, mental health, disease, treatment",
    ),
    "İklim & Enerji": (
        "İklim değişikliği, küresel ısınma, yenilenebilir enerji, güneş ve rüzgar enerjisi, karbon emisyonu, çevre",
        "Climate change, global warming, renewable energy, solar and wind power, carbon emissions, environment",
    ),
    "Spor": (
        "Spor, futbol, basketbol, tenis, maç sonuçları, lig, şampiyona, olimpiyatlar, sporcular",
        "Sports, football, soccer, basketball, tennis, match results, championship, league, olympics, athletes",
    ),
    "Kültür & Sanat": (
        "Kültür, sanat, edebiyat, sergi, müze, müzik, tiyatro, tasarım",
        "Culture, arts, literature, exhibition, museum, music, theater, design",
    ),
    "Sinema & Dizi": (
        "Sinema, filmler, diziler, yönetmenler, oyuncular, film eleştirileri, vizyon tarihleri, festivaller",
        "Cinema, movies, film reviews, TV series, streaming shows, directors, actors, box office",
    ),
    "Video Oyunları & E-Spor": (
        "Video oyunları, PC oyunları, konsol oyunları, PlayStation, Xbox, Nintendo, Steam, e-spor, oyun incelemeleri",
        "Video games, PC gaming, console gaming, PlayStation, Xbox, Nintendo, Steam, esports, game reviews",
    ),
    "Oyun": (
        "Video oyunları, PC oyunları, konsol oyunları, PlayStation, Xbox, Nintendo, Steam, e-spor, oyun incelemeleri",
        "Video games, PC gaming, console gaming, PlayStation, Xbox, Nintendo, Steam, esports, game reviews",
    ),
    "Tarih & Toplum": (
        "Tarih, arkeoloji, toplum, antropoloji, sosyoloji, kültürel miras",
        "History, archaeology, society, anthropology, sociology, cultural heritage",
    ),
    "Eğitim & Kariyer": (
        "Eğitim, üniversite, öğrenciler, akademik araştırma, kariyer, iş gücü",
        "Education, universities, students, academic research, career, workforce",
    ),
    "Seyahat & Coğrafya": (
        "Seyahat, turizm, coğrafya, ülkeler, şehirler, keşif, havacılık",
        "Travel, tourism, geography, destinations, cities, exploration, aviation",
    ),
    "Yapay Zekâ & Teknoloji": (
        "Yapay zeka, büyük dil modelleri, makine öğrenimi, teknoloji şirketleri, çip, donanım",
        "Artificial intelligence, large language models, machine learning, tech companies, chips, hardware",
    ),
    "Yazılım & Siber Güvenlik": (
        "Yazılım geliştirme, programlama, açık kaynak, siber güvenlik, güvenlik açığı, bulut bilişim",
        "Software engineering, programming, open source, cybersecurity, vulnerabilities, cloud computing",
    ),
    "Bilim & Uzay": (
        "Bilim, uzay, astronomi, NASA, teleskop, gezegenler, fizik, biyoloji, bilimsel keşifler",
        "Science, space, astronomy, NASA, telescope, planets, physics, biology, scientific discoveries",
    ),
}

# Sıralama (MMR) eşikleri
MIN_RELEVANCE_SCORE: float = 0.43
FOCUS_RATIO: float = 0.80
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
    DEVICE: str = (
        _RAW_DEVICE if (_RAW_DEVICE == "cpu" or torch.cuda.is_available()) else "cpu"
    )
else:
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
USER_AGENT: str = "VerisEngine/1.0 (+https://localhost)"
