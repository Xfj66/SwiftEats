import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import redis
from sqlalchemy import update

from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order
from src.order.flash_sale_service import (
    ORDER_DLQ_STREAM_KEY,
    ORDER_STREAM_KEY,
    FlashSaleOrderService,
)


@dataclass
class ConsumerMetrics:
    processed_orders: int = 0
    duplicate_skipped: int = 0
    failed_attempts: int = 0
    compensated_orders: int = 0
    dead_lettered: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "processed_orders": self.processed_orders,
            "duplicate_skipped": self.duplicate_skipped,
            "failed_attempts": self.failed_attempts,
            "compensated_orders": self.compensated_orders,
            "dead_lettered": self.dead_lettered,
        }


class OrderStreamConsumer:
    """
    Redis Stream 订单异步削峰消费者组：
    - 消费下单事件 -> 幂等写入 MySQL/SQLite 订单并扣减 DB 库存 -> 提交成功后 XACK；
    - 定时巡检 Pending-List (PEL)，对异常未 ACK 消息执行 XCLAIM 补偿重试与 DLQ 死信隔离。
    """

    def __init__(
        self,
        order_service: FlashSaleOrderService,
        db_manager: DatabaseManager,
        *,
        group_name: str = "order_persister_group",
        consumer_name: str = "worker-1",
        stream_key: str | None = None,
        dlq_stream_key: str = ORDER_DLQ_STREAM_KEY,
        max_retries: int = 3,
        on_order_persisted: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.order_service = order_service
        self.db = db_manager
        self.group_name = group_name
        self.consumer_name = consumer_name
        self.stream_key = stream_key or order_service.stream_key
        self.dlq_stream_key = dlq_stream_key
        self.max_retries = max_retries
        self.on_order_persisted = on_order_persisted

        self.metrics = ConsumerMetrics()
        self._db_write_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.ensure_consumer_group()

    @property
    def _redis(self) -> redis.Redis | None:
        return self.order_service.redis

    def ensure_consumer_group(self) -> None:
        """幂等创建 Redis Stream 消费者组。"""
        if self._redis is not None:
            try:
                self._redis.xgroup_create(
                    name=self.stream_key,
                    groupname=self.group_name,
                    id="0",
                    mkstream=True,
                )
            except redis.exceptions.ResponseError as exc:
                if "BUSYGROUP" not in str(exc):
                    raise
        else:
            self.order_service.fallback.ensure_group(self.stream_key, self.group_name)

    def _xack(self, msg_id: str) -> None:
        if self._redis is not None:
            self._redis.xack(self.stream_key, self.group_name, msg_id)
        else:
            self.order_service.fallback.xack(self.stream_key, self.group_name, msg_id)

    def _send_to_dlq(self, msg_id: str, fields: dict[str, str], reason: str) -> None:
        dlq_payload = {
            **fields,
            "origin_msg_id": msg_id,
            "error_reason": reason[:200],
        }
        if self._redis is not None:
            self._redis.xadd(self.dlq_stream_key, dlq_payload)
        else:
            self.order_service.fallback.xadd(self.dlq_stream_key, dlq_payload)
        self.metrics.dead_lettered += 1

    def _persist_single_order(
        self,
        fields: dict[str, str],
        *,
        before_commit_hook: Callable[[str], None] | None = None,
    ) -> bool:
        """
        单笔订单幂等落库（返回 True 表示新落库，False 表示幂等跳过已存在订单）。
        """
        order_id = fields["order_id"]
        user_id = fields["user_id"]
        store_id = int(fields["store_id"])
        item_id = int(fields["item_id"])
        quantity = int(fields["quantity"])
        unit_price_cents = int(fields["unit_price_cents"])
        user_lng = float(fields.get("user_longitude", "115.8579"))
        user_lat = float(fields.get("user_latitude", "28.6829"))

        with self._db_write_lock:
            with self.db.get_session() as session:
                # 1. 幂等校验：防止 Pending-List 重试导致重复写单与重复扣库存
                existing = session.get(Order, order_id)
                if existing is not None:
                    self.metrics.duplicate_skipped += 1
                    return False

                # 2. 数据库乐观条件扣减（第二道防超卖防线）
                stmt = (
                    update(MenuItem)
                    .where(MenuItem.id == item_id, MenuItem.stock >= quantity)
                    .values(stock=MenuItem.stock - quantity)
                )
                result = session.execute(stmt)
                if result.rowcount == 0:
                    raise RuntimeError(f"数据库库存校验不足: item_id={item_id}, qty={quantity}")

                order = Order(
                    id=order_id,
                    user_id=user_id,
                    store_id=store_id,
                    item_id=item_id,
                    quantity=quantity,
                    total_cents=unit_price_cents * quantity,
                    status="PENDING_PAY",
                    user_longitude=user_lng,
                    user_latitude=user_lat,
                )
                session.add(order)

                if before_commit_hook is not None:
                    before_commit_hook(order_id)

                session.commit()
                self.metrics.processed_orders += 1

        # 供阶段三扩展：落库后自动投递 RabbitMQ 延迟超时关单消息
        if self.on_order_persisted is not None:
            self.on_order_persisted(
                {
                    "order_id": order_id,
                    "user_id": user_id,
                    "store_id": store_id,
                    "item_id": item_id,
                    "quantity": quantity,
                }
            )
        return True

    def consume_once(
        self,
        *,
        batch_size: int = 50,
        block_ms: int = 20,
        before_commit_hook: Callable[[str], None] | None = None,
        skip_ack_for_test: bool = False,
    ) -> int:
        """从消费者组拉取一批新消息并异步落库，返回本次成功 ACK 的消息数。"""
        entries: list[tuple[str, dict[str, str]]] = []
        if self._redis is not None:
            resp = self._redis.xreadgroup(
                groupname=self.group_name,
                consumername=self.consumer_name,
                streams={self.stream_key: ">"},
                count=batch_size,
                block=block_ms,
            )
            if resp:
                entries = resp[0][1]
        else:
            entries = self.order_service.fallback.xreadgroup(
                self.stream_key, self.group_name, self.consumer_name, count=batch_size
            )

        acked = 0
        for msg_id, fields in entries:
            try:
                self._persist_single_order(fields, before_commit_hook=before_commit_hook)
                if not skip_ack_for_test:
                    self._xack(msg_id)
                    acked += 1
            except Exception:
                # 不发送 XACK，保留在 Pending-List 中等待后续补偿
                self.metrics.failed_attempts += 1
        return acked

    def drain_all(self, *, batch_size: int = 100) -> int:
        """循环排空当前 Stream 积压的所有新订单消息（压测与批处理常用）。"""
        total_acked = 0
        while True:
            n = self.consume_once(batch_size=batch_size, block_ms=10)
            total_acked += n
            if n == 0:
                break
        return total_acked

    def pending_count(self) -> int:
        """查询当前消费者组 Pending-List 中尚未 ACK 的消息数量。"""
        if self._redis is not None:
            info = self._redis.xpending(self.stream_key, self.group_name)
            return int(info.get("pending", 0)) if isinstance(info, dict) else 0
        return self.order_service.fallback.pending_count(self.stream_key, self.group_name)

    def compensate_pending(
        self,
        *,
        min_idle_ms: int = 1000,
        batch_size: int = 50,
        before_commit_hook: Callable[[str], None] | None = None,
    ) -> int:
        """
        Pending-List (PEL) 异常补偿任务：
        扫描超过 min_idle_ms 仍未 ACK 的悬挂消息，重新认领落库；
        超过 max_retries 次仍异常的消息自动转入死信队列 (DLQ) 并 ACK 防阻塞。
        """
        claimed_items: list[tuple[str, dict[str, str], int]] = []

        if self._redis is not None:
            pending_list = self._redis.xpending_range(
                name=self.stream_key,
                groupname=self.group_name,
                min="-",
                max="+",
                count=batch_size,
            )
            for item in pending_list:
                idle_ms = int(item.get("time_since_delivered", 0))
                deliveries = int(item.get("times_delivered", 1))
                msg_id = str(item["message_id"])
                if idle_ms < min_idle_ms:
                    continue
                claimed = self._redis.xclaim(
                    name=self.stream_key,
                    groupname=self.group_name,
                    consumername=self.consumer_name,
                    min_idle_time=min_idle_ms,
                    message_ids=[msg_id],
                )
                for cid, cfields in claimed:
                    claimed_items.append((str(cid), dict(cfields), deliveries + 1))
        else:
            claimed_items = self.order_service.fallback.claim_pending(
                self.stream_key,
                self.group_name,
                self.consumer_name,
                min_idle_ms=min_idle_ms,
                count=batch_size,
            )

        recovered = 0
        for msg_id, fields, delivery_count in claimed_items:
            if delivery_count > self.max_retries:
                self._send_to_dlq(msg_id, fields, f"exceeded max_retries={self.max_retries}")
                self._xack(msg_id)
                continue
            try:
                self._persist_single_order(fields, before_commit_hook=before_commit_hook)
                self._xack(msg_id)
                self.metrics.compensated_orders += 1
                recovered += 1
            except Exception as exc:
                self.metrics.failed_attempts += 1
                if delivery_count >= self.max_retries:
                    self._send_to_dlq(msg_id, fields, str(exc))
                    self._xack(msg_id)
        return recovered

    def start_background(self, poll_interval_sec: float = 0.05) -> None:
        """启动后台守护消费线程（供 FastAPI 生产环境持续削峰与自动 PEL 补偿）。"""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            last_comp = time.monotonic()
            while not self._stop_event.is_set():
                n = self.consume_once(batch_size=50, block_ms=50)
                if time.monotonic() - last_comp >= 5.0:
                    self.compensate_pending(min_idle_ms=5000)
                    last_comp = time.monotonic()
                if n == 0:
                    time.sleep(poll_interval_sec)

        self._worker_thread = threading.Thread(
            target=_loop, name="swifteats-order-consumer", daemon=True
        )
        self._worker_thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)