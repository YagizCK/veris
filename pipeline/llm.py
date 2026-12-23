"""
VERIS LLM sağlayıcı katmanı (doğrudan resmi SDK'lar).

Desteklenen sağlayıcılar: local, google_genai, openai, anthropic, openrouter, custom.
"""

from __future__ import annotations

import logging
import os
import random
import re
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

_TRANSIENT_TOKENS = (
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


def _response_headers(exc: Exception) -> dict[str, str]:
    raw = getattr(getattr(exc, "response", None), "headers", None) or {}
    return {str(k).lower(): str(v) for k, v in raw.items()}


def _error_code(exc: Exception) -> Any:
    return getattr(exc, "status_code", None) or getattr(exc, "code", None)


def _parse_duration_sec(val: str) -> float | None:
    s = val.strip().lower()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
        matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", s)
        return sum(float(n) * units[u] for n, u in matches) if matches else None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    headers = _response_headers(exc)

    if ra_ms := headers.get("retry-after-ms"):
        try:
            if (sec := float(ra_ms) / 1000.0) > 0:
                return sec
        except ValueError:
            pass

    if ra := headers.get("retry-after"):
        try:
            if (sec := float(ra)) > 0:
                return sec
        except ValueError:
            try:
                sec = parsedate_to_datetime(ra).timestamp() - time.time()
                if sec > 0:
                    return sec
            except (TypeError, ValueError):
                pass

    if reset_hdr := headers.get("x-ratelimit-reset"):
        try:
            raw_num = float(reset_hdr)
            reset_ts = raw_num / 1000.0 if raw_num > 1e12 else raw_num
            if (sec := reset_ts - time.time()) > 0:
                return sec
        except ValueError:
            pass

    if reset_req := headers.get("x-ratelimit-reset-requests"):
        sec = _parse_duration_sec(reset_req)
        if sec and sec > 0:
            return sec

    msg = str(exc)
    for pattern in (
        r"retry in\s+(\d+(?:\.\d+)?)s",
        r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]",
    ):
        if m := re.search(pattern, msg, flags=re.IGNORECASE):
            return float(m.group(1))
    return None


def _is_non_retryable_quota_error(exc: Exception) -> bool:
    if _response_headers(exc).get("x-should-retry", "").strip().lower() == "false":
        return True
    if _error_code(exc) == 402:
        return True
    msg_low = str(exc).lower()
    return any(pat in msg_low for pat in _NON_RETRYABLE_PATTERNS)


def _is_transient_llm_error(exc: Exception) -> bool:
    if _is_non_retryable_quota_error(exc):
        return False
    if _response_headers(exc).get("x-should-retry", "").strip().lower() == "true":
        return True
    code = _error_code(exc)
    if isinstance(code, int) and code in _TRANSIENT_HTTP_CODES:
        return True
    msg = str(exc).upper()
    return any(tok in msg for tok in _TRANSIENT_TOKENS)


def _call_with_retry(
    fn: Callable[[], _T],
    *,
    provider: str,
    model: str,
    max_attempts: int = 3,
    base_delay: float = 1.5,
) -> _T:
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_attempts or not _is_transient_llm_error(exc):
                raise
            retry_after = _extract_retry_after_seconds(exc)
            if retry_after is not None and retry_after > _MAX_RETRY_WAIT_SEC:
                raise
            if retry_after is not None:
                delay = retry_after + random.uniform(0.3, 1.0)
            else:
                base = 0.8 if provider == "local" else base_delay
                delay = min(
                    _MAX_RETRY_WAIT_SEC,
                    base * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5),
                )
            logger.warning(
                "LLM geçici hata [%s:%s] (%s/%s): %s — %.1fs bekleniyor...",
                provider,
                model,
                attempt,
                max_attempts,
                str(exc)[:140],
                delay,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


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

    raw_base_url = ov.get("base_url")
    if raw_base_url is not None and str(raw_base_url).strip():
        base_url = str(raw_base_url).strip()
    elif provider in ("local", "custom"):
        base_url = os.getenv("LLM_BASE_URL", defaults["base_url"]).strip()
    else:
        base_url = defaults["base_url"]

    if (
        os.getenv("VERIS_IN_DOCKER") == "1" or os.path.exists("/.dockerenv")
    ) and base_url:
        base_url = re.sub(
            r"^(https?://)(localhost|127\.0\.0\.1)(?=[:/]|$)",
            r"\1host.docker.internal",
            base_url,
            flags=re.IGNORECASE,
        )

    raw_key = str(ov.get("api_key") or "").strip()
    api_key = raw_key or _env_api_key_for_provider(provider)
    raw_dt = ov.get("disable_thinking")
    disable_thinking = (
        os.getenv("DISABLE_THINKING", "1" if DISABLE_THINKING else "0") == "1"
        if raw_dt is None
        else bool(raw_dt)
    )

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
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


class VerisLLMClient:
    """Tüm sağlayıcılar için tek tip JSON üretim istemcisi."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._openai_client: OpenAI | None = None
        self._genai_client: Any = None
        self._anthropic_client: Any = None

    def _get_openai(self) -> OpenAI:
        if self._openai_client is None:
            kwargs: dict[str, Any] = {
                "api_key": self.config.api_key or "local-no-key",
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
                raise ValueError("Google Gemini için GEMINI_API_KEY gerekli.")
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
                raise ValueError("Anthropic Claude için ANTHROPIC_API_KEY gerekli.")
            self._anthropic_client = anthropic.Anthropic(
                api_key=self.config.api_key,
                max_retries=0,
                timeout=_DEFAULT_HTTP_TIMEOUT_SEC,
            )
        return self._anthropic_client

    def _call(self, fn: Callable[[], _T], model: str) -> _T:
        return _call_with_retry(fn, provider=self.config.provider, model=model)

    def _generate_google(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        no_think: bool,
    ) -> tuple[str, bool]:
        from google.genai import errors as genai_errors
        from google.genai import types

        client = self._get_google_genai()
        base_cfg = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "response_mime_type": "application/json",
        }
        thinking_off = False
        if no_think and model not in _GOOGLE_THINKING_UNSUPPORTED:
            cfg = types.GenerateContentConfig(
                **base_cfg, thinking_config=types.ThinkingConfig(thinking_budget=0)
            )
            try:
                resp = self._call(
                    lambda: client.models.generate_content(
                        model=model, contents=user_prompt, config=cfg
                    ),
                    model,
                )
                return getattr(resp, "text", None) or "{}", True
            except (genai_errors.ClientError, ValueError, TypeError) as exc:
                if _error_code(exc) == 429 or _is_non_retryable_quota_error(exc):
                    raise
                _GOOGLE_THINKING_UNSUPPORTED.add(model)

        cfg = types.GenerateContentConfig(**base_cfg)
        resp = self._call(
            lambda: client.models.generate_content(
                model=model, contents=user_prompt, config=cfg
            ),
            model,
        )
        return getattr(resp, "text", None) or "{}", thinking_off

    def _generate_anthropic(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> str:
        client = self._get_anthropic()
        resp = self._call(
            lambda: client.messages.create(
                model=model,
                max_tokens=2048,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            ),
            model,
        )
        parts = [
            getattr(b, "text", "")
            for b in (resp.content or [])
            if getattr(b, "type", "") == "text"
        ]
        return "\n".join(parts).strip() or "{}"

    def _generate_openai_compat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        no_think: bool,
    ) -> tuple[str, bool]:
        from openai import BadRequestError, OpenAIError

        client = self._get_openai()
        kwargs: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        thinking_off = False
        if no_think and self.config.provider in ("local", "custom"):
            try:
                resp = self._call(
                    lambda: client.chat.completions.create(
                        **kwargs,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    ),
                    model,
                )
                return resp.choices[0].message.content or "{}", True
            except (BadRequestError, TypeError, ValueError):
                pass

        try:
            resp = self._call(lambda: client.chat.completions.create(**kwargs), model)
        except (BadRequestError, OpenAIError) as exc:
            if _is_transient_llm_error(exc) or _is_non_retryable_quota_error(exc):
                raise
            fallback = {k: v for k, v in kwargs.items() if k != "response_format"}
            resp = self._call(lambda: client.chat.completions.create(**fallback), model)
        return resp.choices[0].message.content or "{}", thinking_off

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        model: str | None = None,
        disable_thinking: bool | None = None,
    ) -> tuple[str, float, bool]:
        active_model = model or self.config.model
        no_think = (
            self.config.disable_thinking
            if disable_thinking is None
            else disable_thinking
        )
        t0 = time.time()

        if self.config.provider == "google_genai":
            raw, thinking_off = self._generate_google(
                active_model, system_prompt, user_prompt, temperature, no_think
            )
        elif self.config.provider == "anthropic":
            raw = self._generate_anthropic(
                active_model, system_prompt, user_prompt, temperature
            )
            thinking_off = False
        else:
            raw, thinking_off = self._generate_openai_compat(
                active_model, system_prompt, user_prompt, temperature, no_think
            )

        return clean_json_output(raw), round(time.time() - t0, 3), thinking_off
