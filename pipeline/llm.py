"""
VERIS Çoklu LLM Sağlayıcı Katmanı (LangChain / LlamaIndex kullanmadan doğrudan resmi SDK'lar).
Desteklenen sağlayıcılar:
- `local`: Yerel llama-server / Ollama / vLLM (OpenAI uyumlu endpoint)
- `google_genai`: Resmi `google-genai` SDK (Gemini modelleri)
- `openai`: Resmi `openai` SDK (https://api.openai.com/v1)
- `anthropic`: Resmi `anthropic` SDK (Claude modelleri)
- `openrouter`: OpenRouter (https://openrouter.ai/api/v1)
- `custom`: Özel OpenAI uyumlu URL (Groq, DeepSeek, Together, vb.)
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI

from pipeline.config import (
    DISABLE_THINKING,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
)

PROVIDER_DEFAULTS: Dict[str, Dict[str, str]] = {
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


def resolve_llm_config(override: Optional[Dict[str, Any]] = None) -> LLMConfig:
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
    elif provider == "local":
        base_url = os.getenv("LLM_BASE_URL", defaults["base_url"]).strip()
    elif provider == "custom":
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
        disable_thinking = os.getenv("DISABLE_THINKING", "1" if DISABLE_THINKING else "0") == "1"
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
    Tüm sağlayıcılar için tek tip JSON üretim arayüzü.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self._openai_client: Optional[OpenAI] = None
        self._genai_client: Any = None
        self._anthropic_client: Any = None

    def _get_openai(self) -> OpenAI:
        if self._openai_client is None:
            kwargs: Dict[str, Any] = {
                "api_key": self.config.api_key or "local-no-key",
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

            if not self.config.api_key:
                raise ValueError(
                    "Google Gemini için API anahtarı gerekli (GEMINI_API_KEY veya profil ayarı)."
                )
            self._genai_client = genai.Client(api_key=self.config.api_key)
        return self._genai_client

    def _get_anthropic(self) -> Any:
        if self._anthropic_client is None:
            import anthropic

            if not self.config.api_key:
                raise ValueError(
                    "Anthropic Claude için API anahtarı gerekli (ANTHROPIC_API_KEY veya profil ayarı)."
                )
            self._anthropic_client = anthropic.Anthropic(api_key=self.config.api_key)
        return self._anthropic_client

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        model: Optional[str] = None,
        disable_thinking: Optional[bool] = None,
    ) -> Tuple[str, float, bool]:
        active_model = model or self.config.model
        should_disable_thinking = (
            self.config.disable_thinking
            if disable_thinking is None
            else disable_thinking
        )
        t0 = time.time()
        thinking_disabled_applied = False

        if self.config.provider == "google_genai":
            from google.genai import types

            client = self._get_google_genai()
            cfg_kwargs: Dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
                "response_mime_type": "application/json",
            }
            if should_disable_thinking:
                try:
                    cfg = types.GenerateContentConfig(
                        **cfg_kwargs,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    )
                    resp = client.models.generate_content(
                        model=active_model,
                        contents=user_prompt,
                        config=cfg,
                    )
                    thinking_disabled_applied = True
                except Exception:
                    cfg = types.GenerateContentConfig(**cfg_kwargs)
                    resp = client.models.generate_content(
                        model=active_model,
                        contents=user_prompt,
                        config=cfg,
                    )
            else:
                cfg = types.GenerateContentConfig(**cfg_kwargs)
                resp = client.models.generate_content(
                    model=active_model,
                    contents=user_prompt,
                    config=cfg,
                )

            raw = getattr(resp, "text", None) or "{}"
            elapsed = round(time.time() - t0, 3)
            return clean_json_output(raw), elapsed, thinking_disabled_applied

        if self.config.provider == "anthropic":
            client = self._get_anthropic()
            resp = client.messages.create(
                model=active_model,
                max_tokens=2048,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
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
        client = self._get_openai()
        request_kwargs: Dict[str, Any] = {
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
                resp = client.chat.completions.create(
                    **request_kwargs,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                thinking_disabled_applied = True
            except Exception:
                resp = client.chat.completions.create(**request_kwargs)
        else:
            try:
                resp = client.chat.completions.create(**request_kwargs)
            except Exception:
                # Bazı OpenAI uyumlu modeller response_format desteklemeyebilir
                fallback_kwargs = dict(request_kwargs)
                fallback_kwargs.pop("response_format", None)
                resp = client.chat.completions.create(**fallback_kwargs)

        elapsed = round(time.time() - t0, 3)
        raw = resp.choices[0].message.content or "{}"
        return clean_json_output(raw), elapsed, thinking_disabled_applied

    def test_connection(self) -> Dict[str, Any]:
        """Seçili sağlayıcı ve modelle kısa bir JSON el sıkışma testi yapar."""
        cleaned, elapsed, thinking_off = self.generate_json(
            system_prompt='Yalnızca {"ok": true} JSON nesnesi döndür.',
            user_prompt="Bağlantı testi.",
            temperature=0.0,
        )
        return {
            "ok": True,
            "provider": self.config.provider,
            "model": self.config.model,
            "elapsed_sec": elapsed,
            "thinking_disabled_applied": thinking_off,
            "sample": cleaned[:120],
        }
