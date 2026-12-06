import hashlib
import json
import random
import threading
import time
from dataclasses import dataclass
from typing import Any

import redis
from cachetools import TTLCache
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import Store

NULL_SENTINEL = "__SWIFTEATS_NULL__"


class SimpleBloomFilter:
    """
    轻量级内存布隆过滤器（纯标准库实现，无 C 编译依赖）：
    用于拦截恶意伪造的不存在 store_id，防止缓存穿透击垮数据库。
    """

    def __init__(self, bit_size: int = 8192, hash_count: int = 3) -> None:
        self.bit_size = bit_size
        self.hash_count = hash_count
        self._bits = bytearray(bit_size // 8 + 1)

    def _hashes(self, item: str) -> list[int]:
        positions: list[int] = []
        raw = item.encode("utf-8")
        for seed in range(self.hash_count):
            digest = hashlib.blake2b(raw + seed.to_bytes(2, "little"), digest_size=8).digest()
            positions.append(int.from_bytes(digest, "little") % self.bit_size)
        return positions

    def add(self, item: str) -> None:
        for pos in self._hashes(item):
            self._bits[pos // 8] |= 1 << (pos % 8)

    def might_contain(self, item: str) -> bool:
        return all((self._bits[pos // 8] & (1 << (pos % 8))) != 0 for pos in self._hashes(item))


@dataclass
class CacheMetrics:
    total_requests: int = 0
    l1_hits: int = 0
    l2_hits: int = 0
    bloom_blocks: int = 0
    null_hits: int = 0
    db_queries: int = 0

    @property
    def hit_rate_pct(self) -> float:
        if self.total_requests == 0:
            return 0.0
        cached = self.l1_hits + self.l2_hits + self.bloom_blocks + self.null_hits
        return round(cached / self.total_requests * 100.0, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "l1_hits": self.l1_hits,
            "l2_hits": self.l2_hits,
            "bloom_blocks": self.bloom_blocks,
            "null_hits": self.null_hits,
            "db_queries": self.db_queries,
            "hit_rate_pct": self.hit_rate_pct,
        }


class StoreMenuCacheService:
    """
    门店与菜单多级缓存服务：
    L1 (本地 TTLCache) -> L2 (Redis / 离线内存降级) -> L3 (MySQL / SQLite)
    集成：布隆过滤器 + 空值缓存防穿透、分段互斥锁+Redis分布式锁防击穿、随机TTL防雪崩。
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Settings | None = None,
        *,
        redis_client: redis.Redis | None = None,
        prefer_local_redis_fallback: bool = False,
        simulated_db_delay_sec: float = 0.0,
    ) -> None:
        self.db = db_manager
        self.settings = settings or get_settings()
        self.simulated_db_delay_sec = simulated_db_delay_sec

        # L1 线程安全本地缓存
        self._l1_lock = threading.RLock()
        self._l1_cache: TTLCache[str, Any] = TTLCache(
            maxsize=self.settings.l1_cache_maxsize,
            ttl=self.settings.l1_cache_ttl_sec,
        )

        # L2 Redis 连接（不可达时自动降级本地带过期时间字典）
        self.redis, self.redis_mode = self._init_redis(
            redis_client=redis_client,
            prefer_fallback=prefer_local_redis_fallback,
        )
        self._l2_fallback_lock = threading.RLock()
        self._l2_fallback: dict[str, tuple[str, float]] = {}

        # 按 store_id 分段的进程内互斥锁表（防止单热点击穿时大量线程同时回源 DB）
        self._key_locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}

        # 布隆过滤器与指标统计
        self.bloom = SimpleBloomFilter(bit_size=8192, hash_count=3)
        self.metrics = CacheMetrics()
        self._metrics_lock = threading.Lock()
        self.warmup_bloom_filter()

    def _init_redis(
        self,
        *,
        redis_client: redis.Redis | None,
        prefer_fallback: bool,
    ) -> tuple[redis.Redis | None, str]:
        if redis_client is not None:
            return redis_client, "custom"
        if not prefer_fallback:
            try:
                client = redis.Redis.from_url(
                    self.settings.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.5,
                )
                client.ping()
                return client, "redis_server"
            except Exception:
                pass
        return None, "memory_fallback"

    def _get_key_lock(self, cache_key: str) -> threading.Lock:
        with self._key_locks_guard:
            lock = self._key_locks.get(cache_key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[cache_key] = lock
            return lock

    def warmup_bloom_filter(self) -> int:
        """启动时扫描全量有效门店 ID 预热布隆过滤器。"""
        with self.db.get_session() as session:
            ids = session.scalars(select(Store.id)).all()
        for sid in ids:
            self.bloom.add(str(sid))
        return len(ids)

    def _l2_get(self, key: str) -> str | None:
        if self.redis is not None:
            try:
                return self.redis.get(key)
            except Exception:
                pass
        with self._l2_fallback_lock:
            entry = self._l2_fallback.get(key)
            if entry is None:
                return None
            val, expire_at = entry
            if time.monotonic() > expire_at:
                del self._l2_fallback[key]
                return None
            return val

    def _l2_set(self, key: str, value: str, ttl_sec: int) -> None:
        if self.redis is not None:
            try:
                self.redis.set(key, value, ex=ttl_sec)
                return
            except Exception:
                pass
        with self._l2_fallback_lock:
            self._l2_fallback[key] = (value, time.monotonic() + ttl_sec)

    def _l2_delete(self, key: str) -> None:
        if self.redis is not None:
            try:
                self.redis.delete(key)
            except Exception:
                pass
        with self._l2_fallback_lock:
            self._l2_fallback.pop(key, None)

    def _query_db_store(self, store_id: int) -> dict[str, Any] | None:
        """回源查询数据库中的门店详情及关联菜品列表。"""
        if self.simulated_db_delay_sec > 0:
            time.sleep(self.simulated_db_delay_sec)

        with self._metrics_lock:
            self.metrics.db_queries += 1

        with self.db.get_session() as session:
            stmt = select(Store).options(selectinload(Store.menu_items)).where(Store.id == store_id)
            store = session.scalar(stmt)
            if store is None:
                return None
            return {
                "id": store.id,
                "name": store.name,
                "category": store.category,
                "rating": store.rating,
                "delivery_fee_cents": store.delivery_fee_cents,
                "avg_prep_minutes": store.avg_prep_minutes,
                "longitude": store.longitude,
                "latitude": store.latitude,
                "is_open": store.is_open,
                "menu_items": [
                    {
                        "id": m.id,
                        "name": m.name,
                        "price_cents": m.price_cents,
                        "stock": m.stock,
                        "is_flash_sale": m.is_flash_sale,
                        "per_user_limit": m.per_user_limit,
                    }
                    for m in store.menu_items
                ],
            }

    def get_store_detail(
        self,
        store_id: int,
        *,
        bypass_bloom: bool = False,
    ) -> dict[str, Any] | None:
        """
        读取门店与菜单详情（完整多级缓存 + 三大防护链路）。
        bypass_bloom=True 仅用于单测专门验证“布隆误判后空值缓存兜底”逻辑。
        """
        with self._metrics_lock:
            self.metrics.total_requests += 1

        # 1. 布隆过滤器前置防穿透
        if not bypass_bloom and not self.bloom.might_contain(str(store_id)):
            with self._metrics_lock:
                self.metrics.bloom_blocks += 1
            return None

        cache_key = f"swifteats:store:{store_id}"

        # 2. L1 本地内存缓存读取
        with self._l1_lock:
            l1_val = self._l1_cache.get(cache_key)
        if l1_val is not None:
            if l1_val == NULL_SENTINEL:
                with self._metrics_lock:
                    self.metrics.null_hits += 1
                return None
            with self._metrics_lock:
                self.metrics.l1_hits += 1
            return l1_val

        # 3. L2 Redis 缓存读取（命中后自动回填 L1）
        l2_raw = self._l2_get(cache_key)
        if l2_raw is not None:
            if l2_raw == NULL_SENTINEL:
                with self._l1_lock:
                    self._l1_cache[cache_key] = NULL_SENTINEL
                with self._metrics_lock:
                    self.metrics.null_hits += 1
                return None
            parsed = json.loads(l2_raw)
            with self._l1_lock:
                self._l1_cache[cache_key] = parsed
            with self._metrics_lock:
                self.metrics.l2_hits += 1
            return parsed

        # 4. 缓存未命中：分段互斥锁 + Redis 分布式锁（防止热点击穿）
        key_lock = self._get_key_lock(cache_key)
        with key_lock:
            # Double-Check L1
            with self._l1_lock:
                l1_again = self._l1_cache.get(cache_key)
            if l1_again is not None:
                if l1_again == NULL_SENTINEL:
                    with self._metrics_lock:
                        self.metrics.null_hits += 1
                    return None
                with self._metrics_lock:
                    self.metrics.l1_hits += 1
                return l1_again

            # Double-Check L2
            l2_again = self._l2_get(cache_key)
            if l2_again is not None:
                if l2_again == NULL_SENTINEL:
                    with self._l1_lock:
                        self._l1_cache[cache_key] = NULL_SENTINEL
                    with self._metrics_lock:
                        self.metrics.null_hits += 1
                    return None
                parsed = json.loads(l2_again)
                with self._l1_lock:
                    self._l1_cache[cache_key] = parsed
                with self._metrics_lock:
                    self.metrics.l2_hits += 1
                return parsed

            # 跨进程分布式互斥锁（连接真实 Redis 时生效）
            dist_lock_key = f"swifteats:lock:store:{store_id}"
            dist_acquired = False
            if self.redis is not None:
                try:
                    dist_acquired = bool(
                        self.redis.set(
                            dist_lock_key,
                            "1",
                            nx=True,
                            ex=self.settings.mutex_lock_ttl_sec,
                        )
                    )
                    if not dist_acquired:
                        time.sleep(0.02)
                        retry_raw = self._l2_get(cache_key)
                        if retry_raw and retry_raw != NULL_SENTINEL:
                            parsed = json.loads(retry_raw)
                            with self._l1_lock:
                                self._l1_cache[cache_key] = parsed
                            with self._metrics_lock:
                                self.metrics.l2_hits += 1
                            return parsed
                except Exception:
                    dist_acquired = False

            try:
                data = self._query_db_store(store_id)
                if data is None:
                    # 写入短 TTL 空值哨兵防穿透
                    self._l2_set(cache_key, NULL_SENTINEL, self.settings.l2_null_ttl_sec)
                    with self._l1_lock:
                        self._l1_cache[cache_key] = NULL_SENTINEL
                    return None

                # 基础 TTL + 随机抖动防雪崩
                jitter_ttl = self.settings.l2_base_ttl_sec + random.randint(
                    0, self.settings.l2_ttl_jitter_sec
                )
                self._l2_set(cache_key, json.dumps(data, ensure_ascii=False), jitter_ttl)
                with self._l1_lock:
                    self._l1_cache[cache_key] = data
                return data
            finally:
                if dist_acquired and self.redis is not None:
                    try:
                        self.redis.delete(dist_lock_key)
                    except Exception:
                        pass

    def invalidate_store(self, store_id: int) -> None:
        """门店或菜品变更时主动失效 L2 + L1 缓存，保障读写一致性。"""
        cache_key = f"swifteats:store:{store_id}"
        self._l2_delete(cache_key)
        with self._l1_lock:
            self._l1_cache.pop(cache_key, None)

    def clear_l1_only(self) -> None:
        """仅清空本地 L1 缓存（用于验证 L2 Redis 命中与回填逻辑）。"""
        with self._l1_lock:
            self._l1_cache.clear()