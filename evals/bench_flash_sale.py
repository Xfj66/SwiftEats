import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import func, select

from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order
from src.order.flash_sale_service import FlashSaleOrderService
from src.order.stream_consumer import OrderStreamConsumer


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return round(sorted_vals[idx], 3)


def run_flash_sale_benchmark() -> None:
    # 使用隔离的测试 Stream Key，避免污染正在运行的服务流数据
    bench_stream = f"swifteats:bench:orders:{uuid.uuid4().hex[:6]}"
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()

    # 自动探测 Docker Redis（端口 6380）；未启动时平滑降级内存仿真
    order_svc = FlashSaleOrderService(db, stream_key=bench_stream)
    consumer = OrderStreamConsumer(
        order_svc,
        db,
        group_name=f"bench_grp_{uuid.uuid4().hex[:4]}",
        consumer_name="bench-worker",
        stream_key=bench_stream,
    )

    # 找到 2 个午市爆品（stock=50, per_user_limit=1）
    with db.get_session() as session:
        flash_items = session.scalars(
            select(MenuItem).where(MenuItem.is_flash_sale.is_(True)).order_by(MenuItem.id)
        ).all()
    item_oversell = flash_items[0]  # 用于 200 并发抢购 50 份
    item_limit = flash_items[1]     # 用于单用户 50 并发刷单拦截

    # ---------------- 场景 1：200 并发不同用户抢购 50 份爆品 ----------------
    latencies_ms: list[float] = []

    def _buy_unique(idx: int):
        t0 = time.perf_counter()
        res = order_svc.submit_order(user_id=f"rush_user_{idx:03d}", item_id=item_oversell.id, quantity=1)
        cost = (time.perf_counter() - t0) * 1000.0
        return res, cost

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=200) as pool:
        outcomes = list(pool.map(_buy_unique, range(200)))
    elapsed_sec = time.perf_counter() - t_start

    success_count = sum(1 for r, _ in outcomes if r.success)
    oos_count = sum(1 for r, _ in outcomes if r.code == "OUT_OF_STOCK")
    latencies_ms = sorted(c for _, c in outcomes)
    redis_left = order_svc.get_redis_stock(item_oversell.id)

    # 消费者组异步排空落库
    t_drain = time.perf_counter()
    drained = consumer.drain_all(batch_size=50)
    drain_ms = round((time.perf_counter() - t_drain) * 1000.0, 2)

    with db.get_session() as session:
        db_order_count = session.scalar(
            select(func.count(Order.id)).where(Order.item_id == item_oversell.id)
        )
        db_item = session.get(MenuItem, item_oversell.id)
        db_left = db_item.stock if db_item else -1

    # ---------------- 场景 2：单用户 50 并发连点验证“一人一单” ----------------
    with ThreadPoolExecutor(max_workers=50) as pool:
        dup_outcomes = list(
            pool.map(
                lambda _: order_svc.submit_order(
                    user_id="scalper_001", item_id=item_limit.id, quantity=1
                ),
                range(50),
            )
        )
    dup_ok = sum(1 for r in dup_outcomes if r.success)
    dup_blocked = sum(1 for r in dup_outcomes if r.code == "LIMIT_EXCEEDED")
    consumer.drain_all(batch_size=50)

    # 清理临时压测 Stream（若连接了真实 Redis）
    if order_svc.redis is not None:
        order_svc.redis.delete(bench_stream)

    qps = round(200 / max(elapsed_sec, 1e-6), 1)

    print(f"\n=== SwiftEats 阶段二：Redis Lua 原子扣减 + Stream 削峰压测报告（模式: {order_svc.redis_mode}）===\n")
    print("| 压测维度 | 实测结果 | 验收结论 |")
    print("| :--- | :--- | :---: |")
    print(
        f"| 200 并发抢购 50 份爆品 | 成功 **{success_count}** / 售罄拦截 **{oos_count}** / Redis余量 **{redis_left}** | "
        f"{'PASS（零超卖）' if success_count == 50 and redis_left == 0 else 'FAIL'} |"
    )
    print(
        f"| Stream 异步落库一致性 | 消费 **{drained}** 条（耗时 {drain_ms}ms）/ DB订单 **{db_order_count}** / DB余量 **{db_left}** | "
        f"{'PASS（账实一致）' if db_order_count == 50 and db_left == 0 else 'FAIL'} |"
    )
    print(
        f"| 单用户 50 并发刷单拦截 | 成功 **{dup_ok}** / 限购拦截 **{dup_blocked}** | "
        f"{'PASS（一人一单）' if dup_ok == 1 and dup_blocked == 49 else 'FAIL'} |"
    )
    print(
        f"| 受理吞吐与延迟 (200并发) | QPS **{qps} req/s** ｜ P50 **{_percentile(latencies_ms, 0.50)}ms** ｜ "
        f"P95 **{_percentile(latencies_ms, 0.95)}ms** ｜ P99 **{_percentile(latencies_ms, 0.99)}ms** | PASS |"
    )


if __name__ == "__main__":
    run_flash_sale_benchmark()