"""
Redis tabanlı sabit pencereli hız sınırlayıcı (rate limiter) + istemci IP çözümleyici.
Redis geçici erişilemezse süreç içi bellek yedeğiyle çalışır.
"""

from __future__ import annotations

import time
from collections import defaultdict

from arq.connections import RedisSettings, create_pool
from fastapi import HTTPException, Request
from redis.exceptions import RedisError

from backend.config import get_settings

_mem_buckets: dict[str, list[float]] = defaultdict(list)


def get_client_ip(request: Request) -> str:
    """Caddy/proxy arkasındaki gerçek istemci IP'sini döner."""
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        first_ip = xff.split(",")[0].strip()
        if first_ip:
            return first_ip
    x_real = request.headers.get("x-real-ip", "").strip()
    if x_real:
        return x_real
    return request.client.host if request.client else "unknown"


async def enforce_rate_limit(
    request: Request,
    bucket: str,
    limit: int,
    window_sec: int,
) -> None:
    """IP + cihaz kimliği bazlı hız sınırı uygular."""
    ip = get_client_ip(request)
    device = (request.headers.get("x-device-id") or "").strip()[:32]
    key = f"veris:rl:{bucket}:{ip}:{device}"

    settings = get_settings()
    try:
        redis = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        try:
            count = await redis.incr(key)
            if count == 1:
                await redis.expire(key, window_sec)
            if count > limit:
                raise HTTPException(
                    status_code=429,
                    detail="Çok fazla istek gönderdiniz. Lütfen biraz bekleyip tekrar deneyin.",
                )
            return
        finally:
            await redis.aclose()
    except HTTPException:
        raise
    except (RedisError, OSError, TimeoutError):
        # Redis erişilemezse süreç içi yedek kontrol
        now = time.time()
        cutoff = now - window_sec
        entries = [ts for ts in _mem_buckets[key] if ts > cutoff]
        if len(entries) >= limit:
            _mem_buckets[key] = entries
            raise HTTPException(
                status_code=429,
                detail="Çok fazla istek gönderdiniz. Lütfen biraz bekleyip tekrar deneyin.",
            ) from None
        entries.append(now)
        _mem_buckets[key] = entries
