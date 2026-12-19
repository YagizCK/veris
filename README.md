# VERIS — Verified Event & Relevance Intelligence System

Kaynak temelli, NLI doğrulamalı, artımlı olay kümelemeli ve çift dilli (TR+EN) kişisel teknoloji/bilim akışı.

## Tek Komutla Çalıştırma (Önerilen)

```bash
cp .env.example .env   # isteğe bağlı (varsayılanlarla da çalışır)
docker compose up -d --build
```

Tek bu komutla **5 servis** otomatik ayağa kalkar:
- **Web Arayüzü (Next.js PWA):** `http://localhost:${WEB_PORT:-3000}` (`.env` içindeki `WEB_PORT` ile port değiştirilebilir; Caddy doğrudan bu porta yönlendirilebilir)
- **Yönetici Paneli (Yalnızca Sunucu IP'si):** `http://localhost:${WEB_PORT:-3000}/admin` (dış IP'lerden `403`, gerekirse `.env` içinde `ADMIN_ALLOWED_IPS` eklenebilir)
- **FastAPI API:** `http://localhost:${API_PORT:-8000}` (Alembic migrasyonu otomatik çalışır)
- **ARQ Worker:** Periyodik ve otomatik 50'şer kartlık haber toplama/sentez işçisi
- **PostgreSQL 16 + `pgvector`** (`veris-postgres`) & **Redis 7** (`veris-redis`)

Durdurmak için:

```bash
docker compose down
```

### LLM Sağlayıcıları (Sunucu Tarafı `.env`)

`.env` dosyasından `LLM_PROVIDER` ve ilgili anahtar/model seçilerek doğrudan resmi SDK'larla değiştirilebilir:
- `local` (`llama-server` / Ollama — konteyner içinden ana makinedeki `localhost:8080` otomatik `host.docker.internal` üzerinden ulaşır)
- `google_genai` (Google Gemini SDK — `GEMINI_API_KEY` + `LLM_MODEL=gemini-2.5-flash`)
- `openai` (OpenAI SDK — `OPENAI_API_KEY` + `LLM_MODEL=gpt-4.1-mini`)
- `anthropic` (Anthropic SDK — `ANTHROPIC_API_KEY` + `LLM_MODEL=claude-3-5-haiku-latest`)
- `openrouter` (`OPENROUTER_API_KEY`)
- `custom` (Özel OpenAI uyumlu `LLM_BASE_URL` + `LLM_API_KEY`)

## Sentetik Halüsinasyon Değerlendirmesi (`eval/`)

```bash
# Docker içindeki veritabanı üzerinde:
docker compose exec backend python -m eval.run_eval --from-db

# Yerel ortamda:
python -m eval.run_eval --from-json veris_output_debug.json
```
