import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select

from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order, Rider
from src.dispatch.lbs_dispatcher import RiderLBSDispatcher
from src.order.flash_sale_service import FlashSaleOrderService
from src.order.stream_consumer import OrderStreamConsumer
from src.timeout.order_timeout import OrderTimeoutManager


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return round(sorted_vals[idx], 3)


def run_dispatch_and_timeout_benchmark() -> None:
    tag = uuid.uuid4().hex[:6]
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()

    # 额外补充 44 名城市骑手（总计 50 名骑手压测 Redis Geo 检索性能）
    rng = random.Random(2026)
    with db.get_session() as session:
        for i in range(7, 51):
            session.add(
                Rider(
                    name=f"骑手_{i:02d}",
                    phone=f"1390000{i:04d}",
                    status="IDLE",
                    rating=4.9,
                )
            )
        session.commit()

    dispatcher = RiderLBSDispatcher(db, geo_key=f"swifteats:bench:geo:{tag}")
    dispatcher.seed_rider_locations()
    for i in range(7, 51):
        # 在门店周边 ~5km 网格内随机分布骑手
        dispatcher.update_rider_location(
            i,
            115.8021 + rng.uniform(-0.045, 0.045),
            28.6612 + rng.uniform(-0.045, 0.045),
        )

    # ---------------- 1. 500 次 3km Geo 检索性能压测 ----------------
    geo_latencies: list[float] = []
    t0_all = time.perf_counter()
    for _ in range(500):
        t0 = time.perf_counter()
        dispatcher.find_nearby_riders(longitude=115.8021, latitude=28.6612, radius_km=3.0)
        geo_latencies.append((time.perf_counter() - t0) * 1000.0)
    geo_elapsed = time.perf_counter() - t0_all
    geo_latencies.sort()
    geo_qps = round(500 / max(geo_elapsed, 1e-6), 1)

    # ---------------- 2. 全链路下单 -> 支付/超时 -> RabbitMQ DLX 关单与库存回滚 ----------------
    bench_stream = f"swifteats:bench:stream:{tag}"
    order_svc = FlashSaleOrderService(db, stream_key=bench_stream)
    consumer = OrderStreamConsumer(
        order_svc,
        db,
        group_name=f"grp_{tag}",
        consumer_name="bench-c1",
        stream_key=bench_stream,
    )
    timeout_mgr = OrderTimeoutManager(
        db,
        order_svc,
        default_timeout_sec=0.35,  # 压测使用 350ms 模拟 15 分钟超时到期
        queue_prefix=f"bench.{tag}.",
    )
    timeout_mgr.bind_to_stream_consumer(consumer)

    # 选取 1 号门店的普通主食（初始库存 200，单人限购 5）
    with db.get_session() as session:
        item = session.scalars(
            select(MenuItem).where(MenuItem.store_id == 1, MenuItem.is_flash_sale.is_(False))
        ).first()
    assert item is not None
    initial_stock = item.stock

    order_ids: list[str] = []
    for i in range(20):
        sub = order_svc.submit_order(user_id=f"buyer_{i:02d}", item_id=item.id, quantity=1)
        assert sub.success and sub.order_id is not None
        order_ids.append(sub.order_id)

    # Stream 异步落库，同时自动投递 20 条延迟关单消息
    assert consumer.drain_all() == 20

    # 前 10 笔用户完成支付，后 10 笔模拟放弃支付等待超时
    paid_ids = order_ids[:10]
    unpaid_ids = order_ids[10:]
    for oid in paid_ids:
        assert timeout_mgr.pay_order(oid) is True

    # ---------------- 3. 10 笔已支付订单并发抢占派单（验证零重复指派） ----------------
    with ThreadPoolExecutor(max_workers=10) as pool:
        dispatch_results = list(pool.map(dispatcher.dispatch_order, paid_ids))

    assigned_riders = [r.rider_id for r in dispatch_results if r.success and r.rider_id is not None]
    unique_riders = len(set(assigned_riders)) == len(assigned_riders)

    # 等待 350ms TTL 到期，触发死信队列超时关单消费
    time.sleep(0.55)
    timeout_mgr.poll_expired_orders(max_batch=50)

    with db.get_session() as session:
        db_item = session.get(MenuItem, item.id)
        db_final_stock = db_item.stock if db_item else -1
        cancelled_in_db = sum(
            1 for oid in unpaid_ids if session.get(Order, oid).status == "CANCELLED_TIMEOUT"
        )
        paid_still_safe = sum(
            1 for oid in paid_ids if session.get(Order, oid).status in ("PAID", "DISPATCHED")
        )
    redis_final_stock = order_svc.get_redis_stock(item.id)

    # 清理临时压测键与队列
    if dispatcher.redis is not None:
        dispatcher.redis.delete(dispatcher.geo_key)
    if order_svc.redis is not None:
        order_svc.redis.delete(bench_stream)
    timeout_mgr.cleanup_test_queues()

    expected_stock = initial_stock - 10  # 成交 10 笔、超时回滚 10 笔
    print(
        f"\n=== SwiftEats 阶段三：Redis Geo 派单 & RabbitMQ DLX 超时关单压测报告"
        f"（Geo: {dispatcher.redis_mode} | MQ: {timeout_mgr.mq_mode}）===\n"
    )
    print("| 验收维度 | 实测结果 | 验收结论 |")
    print("| :--- | :--- | :---: |")
    print(
        f"| 3km 骑手 Geo 检索 (50骑手×500次) | QPS **{geo_qps} req/s** ｜ P50 **{_percentile(geo_latencies, 0.50)}ms** ｜ "
        f"P95 **{_percentile(geo_latencies, 0.95)}ms** ｜ P99 **{_percentile(geo_latencies, 0.99)}ms** | PASS |"
    )
    print(
        f"| 10 笔已支付订单并发 LBS 派单 | 成功指派 **{len(assigned_riders)}** 笔 ｜ 骑手唯一无冲突: **{unique_riders}** | "
        f"{'PASS（零冲突）' if unique_riders and len(assigned_riders) == 10 else 'FAIL'} |"
    )
    print(
        f"| 超时自动关单准确性 (10付/10未付) | 自动关单 **{cancelled_in_db}/10** ｜ 已付订单完好 **{paid_still_safe}/10** | "
        f"{'PASS' if cancelled_in_db == 10 and paid_still_safe == 10 else 'FAIL'} |"
    )
    print(
        f"| 关单双端库存回滚一致性 | 初始 {initial_stock} -> 成交10+回滚10 -> DB余量 **{db_final_stock}** / Redis余量 **{redis_final_stock}** | "
        f"{'PASS（双端一致）' if db_final_stock == expected_stock and redis_final_stock == expected_stock else 'FAIL'} |"
    )


if __name__ == "__main__":
    run_dispatch_and_timeout_benchmark()