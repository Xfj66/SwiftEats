import time
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select

from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order, Rider
from src.dispatch.lbs_dispatcher import RiderLBSDispatcher
from src.order.flash_sale_service import FlashSaleOrderService
from src.order.stream_consumer import OrderStreamConsumer
from src.timeout.order_timeout import OrderTimeoutManager


def _setup_stage3_env(timeout_sec: float = 0.15):
    db = DatabaseManager(prefer_sqlite_memory=True)
    db.seed_sample_data()
    order_svc = FlashSaleOrderService(db, prefer_local_fallback=True)
    consumer = OrderStreamConsumer(order_svc, db)
    dispatcher = RiderLBSDispatcher(db, prefer_local_fallback=True)
    dispatcher.seed_rider_locations()
    timeout_mgr = OrderTimeoutManager(
        db,
        order_svc,
        default_timeout_sec=timeout_sec,
        prefer_local_fallback=True,
    )
    timeout_mgr.bind_to_stream_consumer(consumer)
    return db, order_svc, consumer, dispatcher, timeout_mgr


def test_lbs_3km_radius_skips_busy_and_far_riders():
    """验证 3km 半径自动过滤忙碌骑手(#6)和超距骑手(#5)，精准指派最近空闲骑手(#1)。"""
    db, order_svc, consumer, dispatcher, timeout_mgr = _setup_stage3_env()

    with db.get_session() as session:
        item = session.scalars(select(MenuItem).where(MenuItem.store_id == 1)).first()
    assert item is not None

    sub = order_svc.submit_order(user_id="u_lbs", item_id=item.id, quantity=1)
    consumer.drain_all()
    assert timeout_mgr.pay_order(sub.order_id) is True

    # 3km 内空闲骑手应只有 1, 2, 3, 4（跳过 BUSY 的 6 和 4.3km 外的 5）
    nearby = dispatcher.find_nearby_riders(longitude=115.8021, latitude=28.6612, radius_km=3.0)
    assert [r.rider_id for r in nearby] == [1, 2, 3, 4]

    res = dispatcher.dispatch_order(sub.order_id, radius_km=3.0)
    assert res.success is True
    assert res.rider_id == 1
    assert res.eta_minutes is not None and res.eta_minutes >= 15

    # 送达后骑手恢复 IDLE
    assert dispatcher.complete_delivery(sub.order_id) is True
    with db.get_session() as session:
        assert session.get(Rider, 1).status == "IDLE"
        assert session.get(Order, sub.order_id).status == "COMPLETED"


def test_concurrent_dispatch_prevents_rider_double_assignment():
    """验证 8 笔已支付订单并发争抢 3km 内仅有的 4 名空闲骑手，严格只派 4 单且零重复指派。"""
    db, order_svc, consumer, dispatcher, timeout_mgr = _setup_stage3_env()

    with db.get_session() as session:
        item = session.scalars(
            select(MenuItem).where(MenuItem.store_id == 1, MenuItem.is_flash_sale.is_(False))
        ).first()
    assert item is not None

    oids: list[str] = []
    for i in range(8):
        sub = order_svc.submit_order(user_id=f"u_c_{i}", item_id=item.id, quantity=1)
        assert sub.success and sub.order_id is not None
        oids.append(sub.order_id)
    consumer.drain_all()
    for oid in oids:
        assert timeout_mgr.pay_order(oid) is True

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(dispatcher.dispatch_order, oids))

    ok = [r for r in results if r.success]
    no_rider = [r for r in results if r.code == "NO_IDLE_RIDER"]
    assert len(ok) == 4
    assert len(no_rider) == 4
    assert len({r.rider_id for r in ok}) == 4


def test_unpaid_timeout_cancels_order_and_rolls_back_db_redis_and_user_limit():
    """验证超时未支付订单自动关单，DB/Redis库存同步回滚，且用户限购额度恢复可重新下单。"""
    db, order_svc, consumer, _dispatcher, timeout_mgr = _setup_stage3_env(timeout_sec=0.12)

    with db.get_session() as session:
        flash_item = session.scalars(
            select(MenuItem).where(MenuItem.store_id == 1, MenuItem.is_flash_sale.is_(True))
        ).first()
    assert flash_item is not None
    init_stock = flash_item.stock  # 50

    # 用户抢购 1 份（限购 1 份）
    sub = order_svc.submit_order(user_id="u_timeout", item_id=flash_item.id, quantity=1)
    assert sub.success and sub.order_id is not None
    consumer.drain_all()

    # 未超时前再次购买应被“一人一单”拦截
    blocked = order_svc.submit_order(user_id="u_timeout", item_id=flash_item.id, quantity=1)
    assert blocked.code == "LIMIT_EXCEEDED"

    # 等待 TTL 超时并触发延迟队列关单
    time.sleep(0.18)
    processed = timeout_mgr.poll_expired_orders()
    assert processed == 1

    with db.get_session() as session:
        assert session.get(Order, sub.order_id).status == "CANCELLED_TIMEOUT"
        assert session.get(MenuItem, flash_item.id).stock == init_stock
    assert order_svc.get_redis_stock(flash_item.id) == init_stock

    # 额度已释放，该用户可重新合法抢购
    retry_sub = order_svc.submit_order(user_id="u_timeout", item_id=flash_item.id, quantity=1)
    assert retry_sub.success is True


def test_paid_order_ignores_delayed_timeout_event_idempotently():
    """验证已在超时前完成支付的订单收到延迟消息时幂等忽略，绝不误关单或误加库存。"""
    db, order_svc, consumer, _dispatcher, timeout_mgr = _setup_stage3_env(timeout_sec=0.1)

    with db.get_session() as session:
        item = session.scalars(select(MenuItem).where(MenuItem.store_id == 1)).first()
    assert item is not None
    init_stock = item.stock

    sub = order_svc.submit_order(user_id="u_paid", item_id=item.id, quantity=1)
    consumer.drain_all()
    assert timeout_mgr.pay_order(sub.order_id) is True

    time.sleep(0.15)
    timeout_mgr.poll_expired_orders()

    assert timeout_mgr.metrics.ignored_already_paid == 1
    assert timeout_mgr.metrics.cancelled_timeout_count == 0
    with db.get_session() as session:
        assert session.get(Order, sub.order_id).status == "PAID"
        assert session.get(MenuItem, item.id).stock == init_stock - 1
    assert order_svc.get_redis_stock(item.id) == init_stock - 1