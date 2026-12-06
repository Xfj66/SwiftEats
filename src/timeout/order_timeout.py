import heapq
import json
import threading
import time
from dataclasses import dataclass
from typing import Any

import pika
from sqlalchemy import update

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order
from src.order.flash_sale_service import FlashSaleOrderService
from src.order.stream_consumer import OrderStreamConsumer

DELAY_EXCHANGE = "swifteats.order.delay.exchange"
DELAY_QUEUE = "swifteats.order.delay.queue"
DELAY_ROUTING_KEY = "order.delay"

DLX_EXCHANGE = "swifteats.order.dlx.exchange"
TIMEOUT_QUEUE = "swifteats.order.timeout.queue"
TIMEOUT_ROUTING_KEY = "order.timeout"


@dataclass
class TimeoutMetrics:
    scheduled_count: int = 0
    cancelled_timeout_count: int = 0
    ignored_already_paid: int = 0
    stock_rolled_back_count: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "scheduled_count": self.scheduled_count,
            "cancelled_timeout_count": self.cancelled_timeout_count,
            "ignored_already_paid": self.ignored_already_paid,
            "stock_rolled_back_count": self.stock_rolled_back_count,
        }


class OrderTimeoutManager:
    """
    订单支付超时自动关单与库存回滚管理器：
    - 生产模式：RabbitMQ 延迟队列 (TTL) + 死信交换机 (DLX) 实现 15 分钟未支付自动关单；
    - 离线/单测模式：基于最小堆 (heapq) 的线程安全延迟队列平滑降级；
    - 关单采用 DB CAS 条件更新 + 事务回滚 DB 库存 + Redis Lua 幂等回滚库存与限购额度。
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        order_service: FlashSaleOrderService,
        settings: Settings | None = None,
        *,
        default_timeout_sec: float = 900.0,  # 默认 15 分钟
        prefer_local_fallback: bool = False,
        queue_prefix: str = "",
    ) -> None:
        self.db = db_manager
        self.order_service = order_service
        self.settings = settings or get_settings()
        self.default_timeout_sec = default_timeout_sec
        self.prefer_local_fallback = prefer_local_fallback

        # 支持压测时传入隔离队列前缀，避免与生产 15 分钟 TTL 队列冲突
        self.delay_exchange = f"{queue_prefix}{DELAY_EXCHANGE}"
        self.delay_queue = f"{queue_prefix}{DELAY_QUEUE}"
        self.dlx_exchange = f"{queue_prefix}{DLX_EXCHANGE}"
        self.timeout_queue = f"{queue_prefix}{TIMEOUT_QUEUE}"

        self._mq_lock = threading.Lock()
        self._conn: pika.BlockingConnection | None = None
        self._channel: Any | None = None
        self.mq_mode = self._init_rabbitmq()

        # 离线降级最小堆：(expire_monotonic_ts, seq, payload_dict)
        self._heap_lock = threading.Lock()
        self._heap: list[tuple[float, int, dict[str, Any]]] = []
        self._heap_seq = 0

        self._db_lock = threading.Lock()
        self.metrics = TimeoutMetrics()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    def _init_rabbitmq(self) -> str:
        if self.prefer_local_fallback:
            return "memory_fallback"
        try:
            params = pika.URLParameters(self.settings.rabbitmq_url)
            params.socket_timeout = 2.0
            params.blocked_connection_timeout = 2.0
            conn = pika.BlockingConnection(params)
            ch = conn.channel()

            # 1. 声明死信交换机 (DLX) 与超时关单消费队列
            ch.exchange_declare(exchange=self.dlx_exchange, exchange_type="direct", durable=True)
            ch.queue_declare(queue=self.timeout_queue, durable=True)
            ch.queue_bind(
                queue=self.timeout_queue,
                exchange=self.dlx_exchange,
                routing_key=TIMEOUT_ROUTING_KEY,
            )

            # 2. 声明延迟交换机与带 TTL + DLX 参数的延迟队列
            ch.exchange_declare(exchange=self.delay_exchange, exchange_type="direct", durable=True)
            ch.queue_declare(
                queue=self.delay_queue,
                durable=True,
                arguments={
                    "x-dead-letter-exchange": self.dlx_exchange,
                    "x-dead-letter-routing-key": TIMEOUT_ROUTING_KEY,
                    "x-message-ttl": max(100, int(self.default_timeout_sec * 1000)),
                },
            )
            ch.queue_bind(
                queue=self.delay_queue,
                exchange=self.delay_exchange,
                routing_key=DELAY_ROUTING_KEY,
            )

            self._conn = conn
            self._channel = ch
            return "rabbitmq_server"
        except Exception:
            self._conn = None
            self._channel = None
            return "memory_fallback"

    def bind_to_stream_consumer(self, consumer: OrderStreamConsumer) -> None:
        """将超时延迟投递自动挂载到阶段二 Stream 消费者的落库回调上。"""
        consumer.on_order_persisted = lambda payload: self.schedule_timeout(
            order_id=payload["order_id"],
            user_id=payload["user_id"],
            item_id=int(payload["item_id"]),
            quantity=int(payload["quantity"]),
        )

    def schedule_timeout(
        self,
        *,
        order_id: str,
        user_id: str,
        item_id: int,
        quantity: int,
        timeout_sec: float | None = None,
    ) -> None:
        """投递订单超时检查延迟消息。"""
        ttl_sec = self.default_timeout_sec if timeout_sec is None else timeout_sec
        payload = {
            "order_id": order_id,
            "user_id": user_id,
            "item_id": item_id,
            "quantity": quantity,
        }

        published_to_mq = False
        if self.mq_mode == "rabbitmq_server" and self._channel is not None:
            with self._mq_lock:
                try:
                    ttl_ms = max(50, int(ttl_sec * 1000))
                    self._channel.basic_publish(
                        exchange=self.delay_exchange,
                        routing_key=DELAY_ROUTING_KEY,
                        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        properties=pika.BasicProperties(
                            delivery_mode=2,
                            content_type="application/json",
                            expiration=str(ttl_ms),
                        ),
                    )
                    published_to_mq = True
                except Exception:
                    published_to_mq = False

        if not published_to_mq:
            with self._heap_lock:
                self._heap_seq += 1
                heapq.heappush(self._heap, (time.monotonic() + ttl_sec, self._heap_seq, payload))

        self.metrics.scheduled_count += 1

    def pay_order(self, order_id: str) -> bool:
        """模拟支付回调：CAS 原子将 PENDING_PAY 推进为 PAID，防止与超时关单并发冲突。"""
        with self._db_lock:
            with self.db.get_session() as session:
                res = session.execute(
                    update(Order)
                    .where(Order.id == order_id, Order.status == "PENDING_PAY")
                    .values(status="PAID")
                )
                session.commit()
                return res.rowcount == 1

    def handle_order_timeout(self, payload: dict[str, Any]) -> bool:
        """
        执行单笔订单超时关单：
        - 仅当订单仍处于 PENDING_PAY 时流转为 CANCELLED_TIMEOUT 并回滚 DB + Redis 库存；
        - 已支付或已关闭订单幂等跳过，返回 False。
        """
        order_id = str(payload["order_id"])
        user_id = str(payload["user_id"])
        item_id = int(payload["item_id"])
        quantity = int(payload["quantity"])

        with self._db_lock:
            with self.db.get_session() as session:
                # 1. CAS 条件关单，天然抵御与支付回调的并发竞态
                res = session.execute(
                    update(Order)
                    .where(Order.id == order_id, Order.status == "PENDING_PAY")
                    .values(status="CANCELLED_TIMEOUT")
                )
                if res.rowcount == 0:
                    session.rollback()
                    self.metrics.ignored_already_paid += 1
                    return False

                # 2. 同一事务内回补 MySQL/SQLite 菜品库存
                session.execute(
                    update(MenuItem)
                    .where(MenuItem.id == item_id)
                    .values(stock=MenuItem.stock + quantity)
                )
                session.commit()

        # 3. 调用阶段二 Redis Lua 脚本幂等回补 Redis 库存与用户限购额度
        rolled_back = self.order_service.rollback_stock(
            order_id=order_id,
            item_id=item_id,
            user_id=user_id,
            quantity=quantity,
        )
        self.metrics.cancelled_timeout_count += 1
        if rolled_back:
            self.metrics.stock_rolled_back_count += 1
        return True

    def poll_expired_orders(self, *, max_batch: int = 100) -> int:
        """主动拉取并处理死信队列（或本地延迟堆）中已到期的超时订单，返回处理条数。"""
        processed = 0

        if self.mq_mode == "rabbitmq_server" and self._channel is not None:
            with self._mq_lock:
                for _ in range(max_batch):
                    method_frame, _props, body = self._channel.basic_get(
                        queue=self.timeout_queue, auto_ack=False
                    )
                    if method_frame is None:
                        break
                    try:
                        payload = json.loads(body.decode("utf-8"))
                        self.handle_order_timeout(payload)
                        self._channel.basic_ack(delivery_tag=method_frame.delivery_tag)
                        processed += 1
                    except Exception:
                        self._channel.basic_nack(
                            delivery_tag=method_frame.delivery_tag, requeue=True
                        )
                        break

        # 同步检查本地降级延迟堆
        now = time.monotonic()
        due_items: list[dict[str, Any]] = []
        with self._heap_lock:
            while self._heap and self._heap[0][0] <= now and len(due_items) < max_batch:
                _, _, payload = heapq.heappop(self._heap)
                due_items.append(payload)

        for payload in due_items:
            self.handle_order_timeout(payload)
            processed += 1

        return processed

    def start_background(self, poll_interval_sec: float = 0.2) -> None:
        """启动后台超时关单巡检线程。"""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                self.poll_expired_orders(max_batch=50)
                time.sleep(poll_interval_sec)

        self._worker_thread = threading.Thread(
            target=_loop, name="swifteats-timeout-consumer", daemon=True
        )
        self._worker_thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)

    def cleanup_test_queues(self) -> None:
        """压测结束后清理临时隔离队列，保持 RabbitMQ 控制台整洁。"""
        if self.mq_mode == "rabbitmq_server" and self._channel is not None:
            with self._mq_lock:
                try:
                    self._channel.queue_delete(queue=self.delay_queue)
                    self._channel.queue_delete(queue=self.timeout_queue)
                    self._channel.exchange_delete(exchange=self.delay_exchange)
                    self._channel.exchange_delete(exchange=self.dlx_exchange)
                except Exception:
                    pass