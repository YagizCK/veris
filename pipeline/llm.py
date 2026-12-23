"""
VERIS Çoklu LLM Sağlayıcı Katmanı (LangChain / LlamaIndex kullanmadan doğrudan resmi SDK'lar).

Desteklenen sağlayıcılar:
- `local`: Yerel llama-server / Ollama / vLLM (OpenAI uyumlu endpoint)
- `google_genai`: Resmi `google-genai` SDK (Gemini modelleri)
- `openai`: Resmi `openai` SDK (https://api.openai.com/v1)
- `anthropic`: Resmi `anthropic` SDK (Claude modelleri)
- `openrouter`: OpenRouter (https://openrouter.ai/api/v1)
- `custom`: Özel OpenAI uyumlu URL (Groq, DeepSeek, Together, vb.)

Tek katmanlı dayanıklılık (resilience) politikası:
- Tüm SDK'ların iç retry mekanizmaları kapatılır (`google-genai`: `attempts=1`,
  `openai` / `anthropic`: `max_retries=0`) — çift katmanlı retry patlaması engellenir.
- Tüm sağlayıcılar tek bir merkezi bekleme/retry katmanından geçer:
  1. `x-should-retry: false` ve kalıcı kota/bakiye/günlük-limit hatalarında (`402`,
     `insufficient_quota`, `credit balance is too low`, `PerDay`, `free-models-per-day`,
     `limit: 0`) boşuna retry yapılmaz.
  2. Sunucunun bildirdiği bekleme sinyalleri sırayla okunur:
     `retry-after-ms` -> `Retry-After` (saniye veya HTTP-Date) -> `X-RateLimit-Reset`
     (OpenRouter Unix ms/s epoch) -> `x-ratelimit-reset-requests` (OpenAI/Groq `6s`/`1m30s`)
     -> Google gövdesindeki `RetryInfo.retryDelay` / `retry in Xs`.
  3. Sağlayıcı bazlı ortak soğuma kapısı (`_PROVIDER_COOLDOWN_UNTIL`): 429 alan bir
     iş parçacığı bekleme süresini paylaştığı için paralel diğer iş parçacıkları da
     kayan pencere boşalana kadar API'yi dövmez.
  4. Opsiyonel `LLM_MAX_RPM` hız sınırlayıcı (ör. Gemini Free Tier 15 RPM için `14`,
     OpenRouter `:free` 20 RPM için `18`, ücretli/yerel için `0` = sınırsız).
"""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from openai import OpenAI

from pipeline.config import (
    DISABLE_THINKING,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
)

logger = logging.getLogger("veris.llm")
_T = TypeVar("_T")

_TRANSIENT_HTTP_CODES = {408, 409, 429, 500, 502, 503, 504, 529}
_MAX_RETRY_WAIT_SEC = 90.0
_DEFAULT_HTTP_TIMEOUT_SEC = 60.0

_GOOGLE_THINKING_UNSUPPORTED: set[str] = set()

# Sağlayıcı bazlı ortak hız/soğuma koordinasyonu (thundering herd önleme)
_PACE_LOCK = threading.Lock()
_PROVIDER_COOLDOWN_UNTIL: dict[str, float] = {}
_PROVIDER_NEXT_SLOT: dict[str, float] = {}

_NON_RETRYABLE_PATTERNS = (
    "insufficient_quota",
    "billing_hard_limit_reached",
    "credit balance is too low",
    "insufficient credits",
    "requestsperday",
    "perday",
    "free-models-per-day",
    "daily limit",
    "limit: 0",
    "'quotavalue': '0'",
    '"quotavalue": "0"',
)


def _get_response_headers(exc: Exception) -> dict[str, str]:
    resp = getattr(exc, "response", None)
    raw_headers = getattr(resp, "headers", None)
    if not raw_headers:
        return {}
    try:
        return {str(k).lower(): str(v) for k, v in raw_headers.items()}
    except Exception:
        return {}


def _parse_duration_str(val: str) -> float | None:
    """OpenAI / Groq `x-ratelimit-reset-requests` biçimlerini ('6s', '1m30s', '250ms') saniyeye çevirir."""
    s = val.strip().lower()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass

    total = 0.0
    matched = False
    for num_str, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", s):
        matched = True
        num = float(num_str)
        if unit == "ms":
            total += num / 1000.0
        elif unit == "s":
            total += num
        elif unit == "m":
            total += num * 60.0
        elif unit == "h":
            total += num * 3600.0
    return total if matched else None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Tüm sağlayıcıların HTTP başlıkları ve hata gövdesinden bekleme süresini (saniye) çıkarır."""
    headers = _get_response_headers(exc)

    # 1) retry-after-ms (OpenAI, Anthropic)
    ra_ms = headers.get("retry-after-ms")
    if ra_ms:
        try:
            sec = float(ra_ms) / 1000.0
            if sec > 0:
                return sec
        except ValueError:
            pass

    # 2) Retry-After (OpenAI, Anthropic, OpenRouter, Groq, standart RFC 9110)
    ra = headers.get("retry-after")
    if ra:
        try:
            sec = float(ra)
            if sec > 0:
                return sec
        except ValueError:
            try:
                dt = parsedate_to_datetime(ra)
                sec = dt.timestamp() - time.time()
                if sec > 0:
                    return sec
            except (TypeError, ValueError):
                pass

    # 3) X-RateLimit-Reset (OpenRouter Unix ms epoch veya Unix s epoch)
    reset_hdr = headers.get("x-ratelimit-reset")
    if reset_hdr:
        try:
            raw_num = float(reset_hdr)
            now = time.time()
            # 10^12 üstü değerler milisaniye Unix epoch'tur (OpenRouter)
            reset_ts = raw_num / 1000.0 if raw_num > 1e12 else raw_num
            sec = reset_ts - now
            if sec > 0:
                return sec
        except ValueError:
            pass

    # 4) x-ratelimit-reset-requests (OpenAI / Groq / Together)
    reset_req = headers.get("x-ratelimit-reset-requests")
    if reset_req:
        sec = _parse_duration_str(reset_req)
        if sec is not None and sec > 0:
            return sec

    # 5) Google Gemini gövdesindeki RetryInfo.retryDelay / "Please retry in Xs"
    msg = str(exc)
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]", msg)
    if m2:
        return float(m2.group(1))
    return None


def _is_non_retryable_quota_error(exc: Exception) -> bool:
    """Günlük kota, bakiye/faturalandırma veya sunucunun `x-should-retry: false` dediği kalıcı hatalar."""
    headers = _get_response_headers(exc)
    if headers.get("x-should-retry", "").strip().lower() == "false":
        return True

    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code == 402:
        return True

    msg_low = str(exc).lower()
    return any(pat in msg_low for pat in _NON_RETRYABLE_PATTERNS)


def _is_transient_llm_error(exc: Exception) -> bool:
    if _is_non_retryable_quota_error(exc):
        return False

    headers = _get_response_headers(exc)
    if headers.get("x-should-retry", "").strip().lower() == "true":
        return True

    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(code, int) and code in _TRANSIENT_HTTP_CODES:
        return True

    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in (
            "429",
            "503",
            "529",
            "502",
            "504",
            "UNAVAILABLE",
            "OVERLOADED",
            "RESOURCE_EXHAUSTED",
            "RATE LIMIT",
            "HIGH DEMAND",
            "TIMEOUT",
            "TIMED OUT",
            "CONNECTION RESET",
            "SERVER DISCONNECTED",
        )
    )


def _configured_max_rpm(provider: str) -> float:
    """`.env`'den opsiyonel `LLM_MAX_RPM` hız sınırını okur (`0` = sınırsız)."""
    raw = os.getenv("LLM_MAX_RPM", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            return 0.0
    # Yerel modellerde veya belirtilmemişse yapay hız sınırı koyma
    _ = provider
    return 0.0


def _wait_provider_gate(provider_key: str, max_rpm: float) -> None:
    """
    Paylaşımlı soğuma kapısı (429 cooldown) + opsiyonel RPM hız sınırlayıcı.
    Kilit yalnızca zaman damgası rezervasyonu için tutulur; uyku kilidin dışında yapılır.
    """
    while True:
        now = time.monotonic()
        with _PACE_LOCK:
            cooldown_until = _PROVIDER_COOLDOWN_UNTIL.get(provider_key, 0.0)
            if cooldown_until > now:
                sleep_for = cooldown_until - now
            elif max_rpm > 0.0:
                interval = 60.0 / max_rpm
                next_slot = _PROVIDER_NEXT_SLOT.get(provider_key, 0.0)
                if next_slot > now:
                    reserved = next_slot
                    _PROVIDER_NEXT_SLOT[provider_key] = reserved + interval
                    sleep_for = reserved - now
                else:
                    _PROVIDER_NEXT_SLOT[provider_key] = now + interval
                    return
            else:
                return

        if sleep_for > 0:
            time.sleep(min(sleep_for, _MAX_RETRY_WAIT_SEC))
            # RPM slotu rezerve edildiyse döngüden çık; yalnızca cooldown beklediysek tekrar kontrol et
            if cooldown_until <= now:
                return


def _register_provider_cooldown(provider_key: str, delay_sec: float) -> None:
    if delay_sec <= 0:
        return
    until = time.monotonic() + delay_sec
    with _PACE_LOCK:
        prev = _PROVIDER_COOLDOWN_UNTIL.get(provider_key, 0.0)
        if until > prev:
            _PROVIDER_COOLDOWN_UNTIL[provider_key] = until
        # Soğuma bitişinden önce RPM slotu dağıtmamak için next_slot'u da ileri al
        prev_slot = _PROVIDER_NEXT_SLOT.get(provider_key, 0.0)
        if until > prev_slot:
            _PROVIDER_NEXT_SLOT[provider_key] = until


def _call_with_retry(
    fn: Callable[[], _T],
    *,
    provider: str,
    model: str,
    max_attempts: int = 4,
    base_delay: float = 1.5,
) -> _T:
    provider_key = f"{provider}:{model}"
    max_rpm = _configured_max_rpm(provider)
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        _wait_provider_gate(provider_key, max_rpm)
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if _is_non_retryable_quota_error(exc):
                logger.error(
                    "LLM kalıcı kota/bakiye hatası (%s) — retry atlandı: %s",
                    provider_key,
                    str(exc)[:180],
                )
                raise

            if attempt >= max_attempts or not _is_transient_llm_error(exc):
                raise

            retry_after = _extract_retry_after_seconds(exc)
            if retry_after is not None:
                if retry_after > _MAX_RETRY_WAIT_SEC:
                    logger.warning(
                        "LLM sunucu bekleme süresi çok uzun (%.1fs > %.0fs) — retry atlandı.",
                        retry_after,
                        _MAX_RETRY_WAIT_SEC,
                    )
                    raise
                delay = retry_after + random.uniform(0.3, 1.2)
            else:
                local_base = 0.8 if provider == "local" else base_delay
                delay = min(
                    _MAX_RETRY_WAIT_SEC,
                    local_base * (2 ** (attempt - 1)) + random.uniform(0.0, 0.6),
                )

            # 429 / 529 / 503 gibi kapasite hatalarında tüm paralel iş parçacıklarını ortak soğumaya al
            code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if code in (429, 529) or retry_after is not None:
                _register_provider_cooldown(provider_key, delay)

            logger.warning(
                "LLM geçici hata [%s] (%s/%s): %s — %.1fs sonra tekrar deneniyor...",
                provider_key,
                attempt,
                max_attempts,
                str(exc)[:160],
                delay,
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "local": {
        "label": "Yerel (llama-server / Ollama)",
        "base_url": "http://localhost:8080/v1",
        "default_model": "Qwen3.5-4B-Unsloth-UD-Q4_K_XL-Text-128K",
    },
    "google_genai": {
        "label": "Google Gemini (google-genai)",
        "base_url": "",
        "default_model": "gemini-2.5-flash",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4.1-mini",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "base_url": "",
        "default_model": "claude-3-5-haiku-latest",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "google/gemini-2.5-flash",
    },
    "custom": {
        "label": "Özel OpenAI Uyumlu API",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4.1-mini",
    },
}


@dataclass
class LLMConfig:
    provider: str = "local"
    model: str = LLM_MODEL
    api_key: str = LLM_API_KEY
    base_url: str = LLM_BASE_URL
    disable_thinking: bool = DISABLE_THINKING


def _env_api_key_for_provider(provider: str) -> str:
    env_map = {
        "google_genai": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY"),
        "openai": ("OPENAI_API_KEY", "LLM_API_KEY"),
        "anthropic": ("ANTHROPIC_API_KEY", "LLM_API_KEY"),
        "openrouter": ("OPENROUTER_API_KEY", "LLM_API_KEY"),
        "local": ("LLM_API_KEY",),
        "custom": ("LLM_API_KEY", "OPENAI_API_KEY"),
    }
    for key_name in env_map.get(provider, ("LLM_API_KEY",)):
        val = os.getenv(key_name, "").strip()
        if val and (provider == "local" or val != "local-no-key"):
            return val
    return "local-no-key" if provider == "local" else ""


def resolve_llm_config(override: dict[str, Any] | None = None) -> LLMConfig:
    """Ortam değişkenleri ile isteğe bağlı kullanıcı/DB ayarlarını birleştirir."""
    ov = override or {}
    env_provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).strip().lower()
    provider = str(ov.get("provider") or env_provider).strip().lower()
    if provider not in PROVIDER_DEFAULTS:
        provider = "local"

    defaults = PROVIDER_DEFAULTS[provider]
    explicit_model = str(ov.get("model") or "").strip()
    if explicit_model:
        model = explicit_model
    elif provider == env_provider and os.getenv("LLM_MODEL", "").strip():
        model = os.getenv("LLM_MODEL", "").strip()
    else:
        model = defaults["default_model"]

    # Provider değiştiyse ve base_url override yoksa provider varsayılanını kullan
    raw_base_url = ov.get("base_url")
    if raw_base_url is not None and str(raw_base_url).strip():
        base_url = str(raw_base_url).strip()
    elif provider == "local" or provider == "custom":
        base_url = os.getenv("LLM_BASE_URL", defaults["base_url"]).strip()
    else:
        base_url = defaults["base_url"]

    # Docker konteyneri içindeyken localhost / 127.0.0.1 -> host.docker.internal yönlendirmesi
    in_docker = os.getenv("VERIS_IN_DOCKER") == "1" or os.path.exists("/.dockerenv")
    if in_docker and base_url:
        base_url = re.sub(
            r"^(https?://)(localhost|127\.0\.0\.1)(?=[:/]|$)",
            r"\1host.docker.internal",
            base_url,
            flags=re.IGNORECASE,
        )

    raw_key = str(ov.get("api_key") or "").strip()
    api_key = raw_key if raw_key else _env_api_key_for_provider(provider)

    raw_dt = ov.get("disable_thinking")
    if raw_dt is None:
        disable_thinking = (
            os.getenv("DISABLE_THINKING", "1" if DISABLE_THINKING else "0") == "1"
        )
    else:
        disable_thinking = bool(raw_dt)

    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        disable_thinking=disable_thinking,
    )


def clean_json_output(raw: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "{}").strip())
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


class VerisLLMClient:
    """
    Tüm sağlayıcılar için tek tip, tek katmanlı retry/cooldown destekli JSON üretim arayüzü.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self._openai_client: OpenAI | None = None
        self._genai_client: Any = None
        self._anthropic_client: Any = None

    def _get_openai(self) -> OpenAI:
        if self._openai_client is None:
            kwargs: dict[str, Any] = {
                "api_key": self.config.api_key or "local-no-key",
                # SDK iç retry kapatılır; tek katmanda _call_with_retry yönetir
                "max_retries": 0,
                "timeout": _DEFAULT_HTTP_TIMEOUT_SEC,
            }
            if self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            if self.config.provider == "openrouter":
                kwargs["default_headers"] = {
                    "HTTP-Referer": "https://veris.local",
                    "X-Title": "VERIS",
                }
            self._openai_client = OpenAI(**kwargs)
        return self._openai_client

    def _get_google_genai(self) -> Any:
        if self._genai_client is None:
            from google import genai
            from google.genai import types

            if not self.config.api_key:
                raise ValueError(
                    "Google Gemini için API anahtarı gerekli (GEMINI_API_KEY veya profil ayarı)."
                )
            # SDK'nın retryDelay okumayan varsayılan 5x tenacity retry'ını kapat (attempts=1)
            self._genai_client = genai.Client(
                api_key=self.config.api_key,
                http_options=types.HttpOptions(
                    timeout=int(_DEFAULT_HTTP_TIMEOUT_SEC * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._genai_client

    def _get_anthropic(self) -> Any:
        if self._anthropic_client is None:
            import anthropic

            if not self.config.api_key:
                raise ValueError(
                    "Anthropic Claude için API anahtarı gerekli (ANTHROPIC_API_KEY veya profil ayarı)."
                )
            # SDK iç retry kapatılır; tek katmanda _call_with_retry yönetir
            self._anthropic_client = anthropic.Anthropic(
                api_key=self.config.api_key,
                max_retries=0,
                timeout=_DEFAULT_HTTP_TIMEOUT_SEC,
            )
        return self._anthropic_client

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        model: str | None = None,
        disable_thinking: bool | None = None,
    ) -> tuple[str, float, bool]:
        active_model = model or self.config.model
        should_disable_thinking = (
            self.config.disable_thinking
            if disable_thinking is None
            else disable_thinking
        )
        t0 = time.time()
        thinking_disabled_applied = False

        if self.config.provider == "google_genai":
            from google.genai import errors as genai_errors
            from google.genai import types

            client = self._get_google_genai()
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
                "response_mime_type": "application/json",
            }
            if (
                should_disable_thinking
                and active_model not in _GOOGLE_THINKING_UNSUPPORTED
            ):
                cfg_no_think = types.GenerateContentConfig(
                    **cfg_kwargs,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                )
                try:
                    resp = _call_with_retry(
                        lambda: client.models.generate_content(
                            model=active_model,
                            contents=user_prompt,
                            config=cfg_no_think,
                        ),
                        provider=self.config.provider,
                        model=active_model,
                    )
                    thinking_disabled_applied = True
                except (genai_errors.ClientError, ValueError, TypeError) as exc:
                    status_code = getattr(exc, "code", None) or getattr(
                        exc, "status_code", None
                    )
                    if status_code == 429 or _is_non_retryable_quota_error(exc):
                        raise
                    _GOOGLE_THINKING_UNSUPPORTED.add(active_model)
                    cfg_plain = types.GenerateContentConfig(**cfg_kwargs)
                    resp = _call_with_retry(
                        lambda: client.models.generate_content(
                            model=active_model,
                            contents=user_prompt,
                            config=cfg_plain,
                        ),
                        provider=self.config.provider,
                        model=active_model,
                    )
            else:
                cfg_plain = types.GenerateContentConfig(**cfg_kwargs)
                resp = _call_with_retry(
                    lambda: client.models.generate_content(
                        model=active_model,
                        contents=user_prompt,
                        config=cfg_plain,
                    ),
                    provider=self.config.provider,
                    model=active_model,
                )

            raw = getattr(resp, "text", None) or "{}"
            elapsed = round(time.time() - t0, 3)
            return clean_json_output(raw), elapsed, thinking_disabled_applied

        if self.config.provider == "anthropic":
            client = self._get_anthropic()
            resp = _call_with_retry(
                lambda: client.messages.create(
                    model=active_model,
                    max_tokens=2048,
                    temperature=temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                ),
                provider=self.config.provider,
                model=active_model,
            )
            parts = [
                getattr(block, "text", "")
                for block in (resp.content or [])
                if getattr(block, "type", "") == "text"
            ]
            raw = "\n".join(parts).strip() or "{}"
            elapsed = round(time.time() - t0, 3)
            return clean_json_output(raw), elapsed, False

        # OpenAI / Local (llama-server, Ollama) / OpenRouter / Custom OpenAI-compatible
        from openai import BadRequestError, OpenAIError

        client = self._get_openai()
        request_kwargs: dict[str, Any] = {
            "model": active_model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if should_disable_thinking and self.config.provider in ("local", "custom"):
            try:
                resp = _call_with_retry(
                    lambda: client.chat.completions.create(
                        **request_kwargs,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    ),
                    provider=self.config.provider,
                    model=active_model,
                )
                thinking_disabled_applied = True
            except (BadRequestError, TypeError, ValueError):
                resp = _call_with_retry(
                    lambda: client.chat.completions.create(**request_kwargs),
                    provider=self.config.provider,
                    model=active_model,
                )
        else:
            try:
                resp = _call_with_retry(
                    lambda: client.chat.completions.create(**request_kwargs),
                    provider=self.config.provider,
                    model=active_model,
                )
            except (BadRequestError, OpenAIError) as exc:
                if _is_transient_llm_error(exc) or _is_non_retryable_quota_error(exc):
                    raise
                # Bazı OpenAI uyumlu modeller response_format desteklemeyebilir
                fallback_kwargs = dict(request_kwargs)
                fallback_kwargs.pop("response_format", None)
                resp = _call_with_retry(
                    lambda: client.chat.completions.create(**fallback_kwargs),
                    provider=self.config.provider,
                    model=active_model,
                )

        elapsed = round(time.time() - t0, 3)
        raw = resp.choices[0].message.content or "{}"
        return clean_json_output(raw), elapsed, thinking_disabled_applied
