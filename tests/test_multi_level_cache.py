from concurrent.futures import ThreadPoolExecutor

from src.cache.multi_level_cache import StoreMenuCacheService
from src.db.database import DatabaseManager
from src.db.models import Store


def test_l1_l2_hierarchy_and_backfill():
    """验证 L3 DB -> L2 Redis -> L1 本地缓存逐层命中与回填。"""
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    svc = StoreMenuCacheService(db, prefer_local_redis_fallback=True)

    # 第1次：冷启动回源 DB
    s1 = svc.get_store_detail(1)
    assert s1 is not None and len(s1["menu_items"]) == 3
    assert svc.metrics.db_queries == 1

    # 第2次：直接命中 L1 本地缓存
    s2 = svc.get_store_detail(1)
    assert s2["name"] == s1["name"]
    assert svc.metrics.l1_hits == 1

    # 清空 L1：第3次应命中 L2 并回填 L1
    svc.clear_l1_only()
    s3 = svc.get_store_detail(1)
    assert s3["id"] == 1
    assert svc.metrics.l2_hits == 1
    assert svc.metrics.db_queries == 1


def test_penetration_protection_with_bloom_and_null_sentinel():
    """验证布隆过滤器拦截非法 ID，以及绕过布隆后的空值哨兵兜底防穿透。"""
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    svc = StoreMenuCacheService(db, prefer_local_redis_fallback=True)

    # 1. 布隆过滤器拦截 20 次非法查询，0 次打到 DB
    for _ in range(20):
        assert svc.get_store_detail(999999) is None
    assert svc.metrics.bloom_blocks == 20
    assert svc.metrics.db_queries == 0

    # 2. 模拟布隆极小概率误判（bypass_bloom=True）：仅首次回源 DB，后续 19 次命中空值缓存
    for _ in range(20):
        assert svc.get_store_detail(888888, bypass_bloom=True) is None
    assert svc.metrics.db_queries == 1
    assert svc.metrics.null_hits == 19


def test_breakdown_protection_under_concurrent_hot_key():
    """验证 50 个并发线程同时访问冷启动热点门店，仅放行 1 次 DB 回源。"""
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    svc = StoreMenuCacheService(
        db, prefer_local_redis_fallback=True, simulated_db_delay_sec=0.02
    )

    with ThreadPoolExecutor(max_workers=50) as pool:
        results = list(pool.map(svc.get_store_detail, [2] * 50))

    assert all(r is not None and r["id"] == 2 for r in results)
    assert svc.metrics.db_queries == 1


def test_cache_invalidation_on_store_update():
    """验证数据修改后主动失效缓存，下次读取立即返回最新结果。"""
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    svc = StoreMenuCacheService(db, prefer_local_redis_fallback=True)

    before = svc.get_store_detail(3)
    assert before["delivery_fee_cents"] == 400

    with db.get_session() as session:
        st = session.get(Store, 3)
        st.delivery_fee_cents = 100
        session.commit()

    svc.invalidate_store(3)
    after = svc.get_store_detail(3)
    assert after["delivery_fee_cents"] == 100
    assert svc.metrics.db_queries == 2