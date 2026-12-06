from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import func, select

from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order
from src.order.flash_sale_service import ORDER_DLQ_STREAM_KEY, FlashSaleOrderService
from src.order.stream_consumer import OrderStreamConsumer


def _setup_offline_env():
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    svc = FlashSaleOrderService(db, prefer_local_fallback=True)
    consumer = OrderStreamConsumer(svc, db, max_retries=3)
    with db.get_session() as session:
        flash_item = session.scalars(
            select(MenuItem).where(MenuItem.is_flash_sale.is_(True)).order_by(MenuItem.id)
        ).first()
    assert flash_item is not None
    return db, svc, consumer, flash_item.id


def test_200_concurrent_flash_sale_zero_oversell_and_stream_persist():
    """验证 200 并发抢购 50 份爆品严格零超卖，且 Stream 异步落库后账实一致。"""
    db, svc, consumer, item_id = _setup_offline_env()

    with ThreadPoolExecutor(max_workers=200) as pool:
        results = list(
            pool.map(
                lambda i: svc.submit_order(user_id=f"u_{i}", item_id=item_id, quantity=1),
                range(200),
            )
        )

    assert sum(1 for r in results if r.success) == 50
    assert sum(1 for r in results if r.code == "OUT_OF_STOCK") == 150
    assert svc.get_redis_stock(item_id) == 0

    # Stream 异步消费落库
    acked = consumer.drain_all(batch_size=20)
    assert acked == 50
    assert consumer.pending_count() == 0

    with db.get_session() as session:
        order_cnt = session.scalar(select(func.count(Order.id)).where(Order.item_id == item_id))
        db_item = session.get(MenuItem, item_id)
        assert order_cnt == 50
        assert db_item is not None and db_item.stock == 0


def test_per_user_limit_prevents_duplicate_rush():
    """验证同一用户 30 并发抢购限购 1 份的爆品，仅允许成交 1 单。"""
    _, svc, _, item_id = _setup_offline_env()

    with ThreadPoolExecutor(max_workers=30) as pool:
        results = list(
            pool.map(
                lambda _: svc.submit_order(user_id="same_user", item_id=item_id, quantity=1),
                range(30),
            )
        )

    assert sum(1 for r in results if r.success) == 1
    assert sum(1 for r in results if r.code == "LIMIT_EXCEEDED") == 29
    assert svc.get_redis_stock(item_id) == 49


def test_pending_list_compensation_recovers_failed_db_commit():
    """验证落库瞬间异常未 ACK 的消息停留在 PEL，经补偿扫描后成功落库并 ACK。"""
    db, svc, consumer, item_id = _setup_offline_env()

    sub = svc.submit_order(user_id="u_retry", item_id=item_id, quantity=1)
    assert sub.success and sub.order_id is not None

    # 模拟首次消费时数据库短暂抖动抛出异常
    def _boom(_oid: str):
        raise RuntimeError("simulated transient db error")

    acked = consumer.consume_once(before_commit_hook=_boom)
    assert acked == 0
    assert consumer.pending_count() == 1
    assert consumer.metrics.failed_attempts == 1

    # 执行 Pending-List 补偿（min_idle_ms=0 立即扫描）
    recovered = consumer.compensate_pending(min_idle_ms=0)
    assert recovered == 1
    assert consumer.pending_count() == 0
    assert consumer.metrics.compensated_orders == 1

    with db.get_session() as session:
        order = session.get(Order, sub.order_id)
        assert order is not None and order.status == "PENDING_PAY"


def test_idempotent_consumption_when_crash_happens_after_commit_before_ack():
    """验证 DB 已提交但 XACK 前进程崩溃时，PEL 重试幂等跳过，绝不重复建单或二次扣库存。"""
    db, svc, consumer, item_id = _setup_offline_env()

    sub = svc.submit_order(user_id="u_idem", item_id=item_id, quantity=1)
    assert sub.success and sub.order_id is not None

    # 模拟落库成功但未发 XACK（skip_ack_for_test=True）
    consumer.consume_once(skip_ack_for_test=True)
    assert consumer.pending_count() == 1

    # 补偿扫描重新投递同一条消息
    recovered = consumer.compensate_pending(min_idle_ms=0)
    assert recovered == 1
    assert consumer.pending_count() == 0
    assert consumer.metrics.duplicate_skipped == 1

    # 核验数据库仅扣减了 1 份库存（50 -> 49）
    with db.get_session() as session:
        db_item = session.get(MenuItem, item_id)
        assert db_item is not None and db_item.stock == 49


def test_dlq_isolation_and_idempotent_stock_rollback():
    """验证连续失败超限的消息自动进入死信流，以及库存回滚脚本的幂等性。"""
    _, svc, consumer, item_id = _setup_offline_env()

    sub = svc.submit_order(user_id="u_dlq", item_id=item_id, quantity=1)
    assert sub.success and sub.order_id is not None
    assert svc.get_redis_stock(item_id) == 49

    def _always_fail(_oid: str):
        raise RuntimeError("persistent poison error")

    # 消费 1 次失败 + 补偿 2 次失败（累计 3 次达到 max_retries -> 自动送入 DLQ 并 ACK）
    consumer.consume_once(before_commit_hook=_always_fail)
    consumer.compensate_pending(min_idle_ms=0, before_commit_hook=_always_fail)
    consumer.compensate_pending(min_idle_ms=0, before_commit_hook=_always_fail)

    assert consumer.pending_count() == 0
    assert consumer.metrics.dead_lettered == 1
    assert svc.fallback.xlen(ORDER_DLQ_STREAM_KEY) == 1

    # 验证幂等库存回滚：连续调用 2 次同一订单回滚，库存仅恢复 +1（49 -> 50）
    assert svc.rollback_stock(order_id=sub.order_id, item_id=item_id, user_id="u_dlq", quantity=1) is True
    assert svc.rollback_stock(order_id=sub.order_id, item_id=item_id, user_id="u_dlq", quantity=1) is False
    assert svc.get_redis_stock(item_id) == 50