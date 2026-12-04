from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, cast

from redis import Redis
from redis.exceptions import RedisError

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class _MemoryEntry:
    value: str
    expires_at: float


@dataclass
class _QuotaBucket:
    count: int
    reset_at: float


class CacheAndQuotaStore:
    """Redis-backed cache and API-quota ledger with an in-memory fallback."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._memory: dict[str, _MemoryEntry] = {}
        self._quotas: dict[str, _QuotaBucket] = {}
        self._redis: Redis | None = None
        self._redis_checked = False

    def _get_redis(self) -> Redis | None:
        if self._redis_checked:
            return self._redis
        with self._lock:
            if self._redis_checked:
                return self._redis
            self._redis_checked = True
            if not self._settings.redis_url:
                return None
            try:
                client = Redis.from_url(
                    self._settings.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                )
                client.ping()
                self._redis = client
            except (RedisError, OSError) as exc:
                logger.info(
                    "Redis unavailable (%s); using in-memory cache and quota store",
                    exc.__class__.__name__,
                )
                self._redis = None
            return self._redis

    def ping(self) -> bool:
        """Return True if Redis responds to PING."""
        client = self._get_redis()
        if client is None:
            return False
        try:
            return bool(client.ping())
        except RedisError:
            return False

    def get_json(self, key: str) -> Any | None:
        """Read and deserialize JSON value for `key`, or return None on miss."""
        client = self._get_redis()
        if client is not None:
            try:
                raw = cast(str | None, client.get(key))
                if raw is not None:
                    return json.loads(raw)
                return None
            except (RedisError, json.JSONDecodeError):
                pass

        with self._lock:
            entry = self._memory.get(key)
            if entry is None:
                return None
            if time.monotonic() >= entry.expires_at:
                self._memory.pop(key, None)
                return None
            return json.loads(entry.value)

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Serialize `value` as JSON and cache it for `ttl_seconds`."""
        ttl = ttl_seconds or self._settings.cache_default_ttl_seconds
        serialized = json.dumps(value)

        client = self._get_redis()
        if client is not None:
            try:
                client.setex(key, ttl, serialized)
                return
            except RedisError:
                pass

        with self._lock:
            self._memory[key] = _MemoryEntry(
                value=serialized,
                expires_at=time.monotonic() + ttl,
            )

    def delete(self, key: str) -> None:
        """Remove a cached key if present."""
        client = self._get_redis()
        if client is not None:
            try:
                client.delete(key)
            except RedisError:
                pass
        with self._lock:
            self._memory.pop(key, None)

    def consume_quota(
        self,
        provider: str,
        units: int,
        *,
        limit: int | None = None,
        window_seconds: int | None = None,
    ) -> bool:
        """Attempt to reserve `units` of API quota. Returns False if budget exceeded."""
        effective_limit = limit if limit is not None else self._settings.youtube_daily_quota_limit
        window = window_seconds or self._settings.api_quota_window_seconds
        quota_key = f"quota:{provider}"

        client = self._get_redis()
        if client is not None:
            try:
                current_raw: Any = client.get(quota_key)
                current = int(current_raw) if current_raw is not None else 0
                if current + units > effective_limit:
                    return False
                new_val: Any = client.incrby(quota_key, units)
                new_val = int(new_val)
                if new_val == units:
                    client.expire(quota_key, window)
                return True
            except RedisError:
                pass

        now = time.monotonic()
        with self._lock:
            bucket = self._quotas.get(quota_key)
            if bucket is None or now >= bucket.reset_at:
                bucket = _QuotaBucket(count=0, reset_at=now + window)
                self._quotas[quota_key] = bucket
            if bucket.count + units > effective_limit:
                return False
            bucket.count += units
            return True

    def get_quota_usage(self, provider: str) -> int:
        """Return currently consumed quota units for `provider`."""
        quota_key = f"quota:{provider}"
        client = self._get_redis()
        if client is not None:
            try:
                raw = cast(str | None, client.get(quota_key))
                return int(raw) if raw is not None else 0
            except RedisError:
                pass

        now = time.monotonic()
        with self._lock:
            bucket = self._quotas.get(quota_key)
            if bucket is None or now >= bucket.reset_at:
                return 0
            return bucket.count

    def close(self) -> None:
        """Close underlying Redis connection pool if open."""
        if self._redis is not None:
            try:
                self._redis.close()
            except RedisError:
                pass
            self._redis = None
