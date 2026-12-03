from __future__ import annotations

from app.core.config import Settings
from app.integrations.cache import CacheAndQuotaStore


def test_cache_and_quota_memory_fallback(test_settings: Settings) -> None:
    store = CacheAndQuotaStore(test_settings)
    assert store.ping() is False

    store.set_json("sample:key", {"hello": "world"}, ttl_seconds=60)
    assert store.get_json("sample:key") == {"hello": "world"}

    store.delete("sample:key")
    assert store.get_json("sample:key") is None

    assert store.consume_quota("youtube", 60, limit=100, window_seconds=3600) is True
    assert store.consume_quota("youtube", 40, limit=100, window_seconds=3600) is True
    assert store.consume_quota("youtube", 1, limit=100, window_seconds=3600) is False
    assert store.get_quota_usage("youtube") == 100
