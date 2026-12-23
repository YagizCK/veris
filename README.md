# VERIS — Doğrulanmış Haber ve İlgi Akışı Sistemi

Kaynak temelli, NLI doğrulamalı, artımlı olay kümelemeli ve çift dilli (TR+EN) kişisel haber akışı.

## Tek Komutla Çalıştırma (Önerilen)

```bash
cp .env.example .env   # isteğe bağlı (varsayılanlarla da çalışır)
docker compose up -d --build
```

Tek bu komutla **3 servis** otomatik ayağa kalkar:
- **Web Arayüzü (Next.js PWA):** `http://localhost:${WEB_PORT:-3000}` (`.env` içindeki `WEB_PORT` ile port değiştirilebilir; Caddy doğrudan bu porta yönlendirilebilir)
- **Yönetici Paneli:** `http://localhost:${WEB_PORT:-3000}/admin`
- **FastAPI API:** `http://localhost:${API_PORT:-8000}` (tablolar açılışta otomatik oluşturulur; açılışta ve saatte bir otomatik tarama + `BackgroundTasks` ile çalışır)
- **PostgreSQL 16 + `pgvector`** (`veris-postgres`)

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

## Dokümanlar

- `VERIS_Proje_Tanitim.pdf` — Çıktıya hazır, ekran görüntülü proje tanıtım raporu (8 sayfa)
- `VERIS_Proje_Cercevesi.pdf` — Proje çerçevesi, kapsam, iş paketleri ve doğrulama özeti (2 sayfa)
- `VERIS_Proje_Sunumu.pdf` — Ders sunumu slaytları (7 slayt)
