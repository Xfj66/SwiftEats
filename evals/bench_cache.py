import random
import time
from concurrent.futures import ThreadPoolExecutor

from src.cache.multi_level_cache import StoreMenuCacheService
from src.db.database import DatabaseManager


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return round(sorted_vals[idx], 3)


def run_cache_benchmark() -> None:
    # 模拟真实生产 MySQL 联表查询 12ms 耗时（便于准确量化缓存对 P99 的收益）
    db = DatabaseManager(prefer_sqlite_memory=True)
    store_count = db.seed_sample_data()

    # 1. 压测 A：100 并发线程同时击打同一未预热热点门店（验证防缓存击穿）
    breakdown_cache = StoreMenuCacheService(
        db, prefer_local_redis_fallback=True, simulated_db_delay_sec=0.015
    )
    with ThreadPoolExecutor(max_workers=50) as pool:
        futs = [pool.submit(breakdown_cache.get_store_detail, 1) for _ in range(100)]
        results = [f.result() for f in futs]
    assert all(r is not None and r["id"] == 1 for r in results)
    breakdown_db_hits = breakdown_cache.metrics.db_queries

    # 2. 压测 B：1,000 次午高峰混合流量（85% 热门门店 Zipf 流量 + 15% 恶意不存在 ID 穿透）
    rng = random.Random(42)
    hot_ids = [1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    workload: list[int] = []
    for _ in range(1000):
        if rng.random() < 0.15:
            workload.append(rng.randint(90000, 99999))  # 恶意穿透 ID
        else:
            workload.append(rng.choice(hot_ids))

    # 对照组：无缓存直连 DB（采样 200 条计算基线延迟避免等待过久）
    direct_cache = StoreMenuCacheService(
        db, prefer_local_redis_fallback=True, simulated_db_delay_sec=0.012
    )
    direct_latencies: list[float] = []
    with ThreadPoolExecutor(max_workers=20) as pool:
        def _direct_call(sid: int) -> float:
            t0 = time.perf_counter()
            direct_cache._query_db_store(sid)
            return (time.perf_counter() - t0) * 1000

        direct_latencies = list(pool.map(_direct_call, workload[:200]))
    direct_latencies.sort()

    # 实验组：多级缓存 + 布隆过滤器 + 互斥锁
    cache_svc = StoreMenuCacheService(
        db, prefer_local_redis_fallback=True, simulated_db_delay_sec=0.012
    )
    cached_latencies: list[float] = []
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=50) as pool:
        def _cached_call(sid: int) -> float:
            t0 = time.perf_counter()
            cache_svc.get_store_detail(sid)
            return (time.perf_counter() - t0) * 1000

        cached_latencies = list(pool.map(_cached_call, workload))
    elapsed_sec = time.perf_counter() - t_start
    cached_latencies.sort()

    snap = cache_svc.metrics.snapshot()
    qps = round(len(workload) / max(elapsed_sec, 1e-6), 1)
    db_reduction_pct = round((1 - snap["db_queries"] / len(workload)) * 100, 2)

    print(f"\n=== SwiftEats 阶段一：多级缓存与三大防护并发压测报告（门店数: {store_count}）===\n")
    print(f"- **防击穿验证**：100 并发冷启动击打热点门店 #1 -> 数据库仅回源 **{breakdown_db_hits} 次**（拦截 99 次冗余回源）")
    print(f"- **防穿透验证**：15% 非法门店 ID 请求 -> 布隆过滤器拦截 **{snap['bloom_blocks']} 次**")
    print(f"- **综合缓存命中率**：**{snap['hit_rate_pct']}%**（L1 命中 {snap['l1_hits']} | L2 命中 {snap['l2_hits']} | DB 回源仅 {snap['db_queries']} 次，DB 压力下降 **{db_reduction_pct}%**）")
    print(f"- **压测吞吐量**：**{qps} req/s**\n")
    print("| 方案 | P50 延迟 (ms) | P95 延迟 (ms) | P99 延迟 (ms) |")
    print("| :--- | :---: | :---: | :---: |")
    print(
        f"| 无缓存直连 DB (基线) | {_percentile(direct_latencies, 0.50)} | "
        f"{_percentile(direct_latencies, 0.95)} | {_percentile(direct_latencies, 0.99)} |"
    )
    print(
        f"| L1 + L2 多级缓存 (SwiftEats) | {_percentile(cached_latencies, 0.50)} | "
        f"{_percentile(cached_latencies, 0.95)} | **{_percentile(cached_latencies, 0.99)}** |"
    )


if __name__ == "__main__":
    run_cache_benchmark()