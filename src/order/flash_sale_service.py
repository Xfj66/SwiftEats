import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

import redis
from pydantic import BaseModel
from sqlalchemy import select

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import MenuItem
from src.order.lua_scripts import FLASH_SALE_ORDER_LUA, ROLLBACK_STOCK_LUA

ORDER_STREAM_KEY = "swifteats:stream:orders"
ORDER_DLQ_STREAM_KEY = "swifteats:stream:orders:dlq"
ROLLBACK_SET_KEY = "swifteats:rolled_back_orders"


class OrderSubmitResult(BaseModel):
    """秒杀/下单网关的即时受理结果（异步削峰，毫秒级返回）。"""

    success: bool
    code: str  # OK / OUT_OF_STOCK / LIMIT_EXCEEDED / NOT_PREHEATED / INVALID_QUANTITY
    message: str
    order_id: str | None = None
    stream_msg_id: str | None = None
    remaining_stock: int | None = None


@dataclass
class _PendingEntry:
    msg_id: str
    fields: dict[str, str]
    consumer: str
    delivered_at: float
    delivery_count: int


class InMemoryStreamAndStockBackend:
    """
    线程安全的离线内存仿真后端（与 Redis Lua + Redis Stream + PEL 语义完全对齐）：
    仅在未连接 Docker Redis 时启用，确保单测与离线开发无需依赖外部进程。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stocks: dict[int, int] = {}
        self._bought: dict[int, dict[str, int]] = {}
        self._rolled_back: set[str] = set()

        self._seq: int = 0
        self._streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self._group_cursor: dict[tuple[str, str], int] = {}
        self._pel: dict[tuple[str, str], dict[str, _PendingEntry]] = {}

    def set_stock(self, item_id: int, stock: int, *, reset_bought: bool = True) -> None:
        with self._lock:
            self._stocks[item_id] = stock
            if reset_bought:
                self._bought[item_id] = {}

    def get_stock(self, item_id: int) -> int | None:
        with self._lock:
            return self._stocks.get(item_id)

    def atomic_flash_sale(
        self,
        *,
        item_id: int,
        user_id: str,
        quantity: int,
        per_user_limit: int,
        order_id: str,
        store_id: int,
        unit_price_cents: int,
        user_longitude: float,
        user_latitude: float,
        stream_key: str = ORDER_STREAM_KEY,
    ) -> tuple[int, int, str]:
        with self._lock:
            if item_id not in self._stocks:
                return -1, 0, ""
            stock = self._stocks[item_id]
            if quantity <= 0:
                return -4, stock, ""

            user_map = self._bought.setdefault(item_id, {})
            bought = user_map.get(user_id, 0)
            if bought + quantity > per_user_limit:
                return -2, bought, ""
            if stock < quantity:
                return -3, stock, ""

            remaining = stock - quantity
            self._stocks[item_id] = remaining
            user_map[user_id] = bought + quantity

            self._seq += 1
            msg_id = f"{int(time.time() * 1000)}-{self._seq}"
            fields = {
                "order_id": order_id,
                "user_id": user_id,
                "store_id": str(store_id),
                "item_id": str(item_id),
                "quantity": str(quantity),
                "unit_price_cents": str(unit_price_cents),
                "user_longitude": str(user_longitude),
                "user_latitude": str(user_latitude),
            }
            self._streams.setdefault(stream_key, []).append((msg_id, fields))
            return 1, remaining, msg_id

    def atomic_rollback(self, *, order_id: str, item_id: int, user_id: str, quantity: int) -> int:
        with self._lock:
            if order_id in self._rolled_back or quantity <= 0:
                return 0
            self._rolled_back.add(order_id)
            self._stocks[item_id] = self._stocks.get(item_id, 0) + quantity
            user_map = self._bought.setdefault(item_id, {})
            bought = user_map.get(user_id, 0)
            if bought <= quantity:
                user_map.pop(user_id, None)
            else:
                user_map[user_id] = bought - quantity
            return 1

    # ---------------- Stream & PEL 仿真接口 ----------------
    def ensure_group(self, stream_key: str, group_name: str) -> None:
        with self._lock:
            self._streams.setdefault(stream_key, [])
            self._group_cursor.setdefault((stream_key, group_name), 0)
            self._pel.setdefault((stream_key, group_name), {})

    def xadd(self, stream_key: str, fields: dict[str, str]) -> str:
        with self._lock:
            self._seq += 1
            msg_id = f"{int(time.time() * 1000)}-{self._seq}"
            self._streams.setdefault(stream_key, []).append((msg_id, dict(fields)))
            return msg_id

    def xlen(self, stream_key: str) -> int:
        with self._lock:
            return len(self._streams.get(stream_key, []))

    def xreadgroup(
        self, stream_key: str, group_name: str, consumer_name: str, count: int = 50
    ) -> list[tuple[str, dict[str, str]]]:
        with self._lock:
            entries = self._streams.setdefault(stream_key, [])
            cursor = self._group_cursor.get((stream_key, group_name), 0)
            batch = entries[cursor : cursor + count]
            self._group_cursor[(stream_key, group_name)] = cursor + len(batch)

            pel_map = self._pel.setdefault((stream_key, group_name), {})
            now = time.monotonic()
            for msg_id, fields in batch:
                pel_map[msg_id] = _PendingEntry(
                    msg_id=msg_id,
                    fields=dict(fields),
                    consumer=consumer_name,
                    delivered_at=now,
                    delivery_count=1,
                )
            return [(mid, dict(f)) for mid, f in batch]

    def xack(self, stream_key: str, group_name: str, msg_id: str) -> int:
        with self._lock:
            pel_map = self._pel.get((stream_key, group_name), {})
            return 1 if pel_map.pop(msg_id, None) is not None else 0

    def pending_count(self, stream_key: str, group_name: str) -> int:
        with self._lock:
            return len(self._pel.get((stream_key, group_name), {}))

    def claim_pending(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        min_idle_ms: int,
        count: int = 50,
    ) -> list[tuple[str, dict[str, str], int]]:
        with self._lock:
            pel_map = self._pel.get((stream_key, group_name), {})
            now = time.monotonic()
            claimed: list[tuple[str, dict[str, str], int]] = []
            for entry in list(pel_map.values()):
                idle_ms = (now - entry.delivered_at) * 1000.0
                if idle_ms >= min_idle_ms:
                    entry.consumer = consumer_name
                    entry.delivered_at = now
                    entry.delivery_count += 1
                    claimed.append((entry.msg_id, dict(entry.fields), entry.delivery_count))
                    if len(claimed) >= count:
                        break
            return claimed


class FlashSaleOrderService:
    """
    高并发秒杀与外卖下单受理服务：
    1. 启动预热菜品元数据与库存至 Redis；
    2. 抢购热路径通过 Redis Lua 单次网络往返完成限购、防超卖扣减与写入 Stream；
    3. 提供幂等库存回滚接口供后续超时关单调用。
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Settings | None = None,
        *,
        redis_client: redis.Redis | None = None,
        prefer_local_fallback: bool = False,
        stream_key: str = ORDER_STREAM_KEY,
    ) -> None:
        self.db = db_manager
        self.settings = settings or get_settings()
        self.stream_key = stream_key

        self.redis, self.redis_mode = self._init_redis(
            redis_client=redis_client,
            prefer_fallback=prefer_local_fallback,
        )
        self.fallback = InMemoryStreamAndStockBackend()

        self._order_script = (
            self.redis.register_script(FLASH_SALE_ORDER_LUA) if self.redis is not None else None
        )
        self._rollback_script = (
            self.redis.register_script(ROLLBACK_STOCK_LUA) if self.redis is not None else None
        )

        # 菜品只读元数据缓存（store_id / price_cents / per_user_limit），避免热路径查 DB
        self._item_meta: dict[int, dict[str, Any]] = {}
        self.preheat_inventory()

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
                    socket_timeout=2.0,
                )
                client.ping()
                return client, "redis_server"
            except Exception:
                pass
        return None, "memory_fallback"

    @staticmethod
    def _stock_key(item_id: int) -> str:
        return f"swifteats:stock:{item_id}"

    @staticmethod
    def _bought_key(item_id: int) -> str:
        return f"swifteats:bought:{item_id}"

    def preheat_inventory(self, *, reset_purchase_records: bool = True) -> int:
        """从数据库加载全量菜品库存与限购规则，预热到 Redis（或本地仿真后端）。"""
        with self.db.get_session() as session:
            items = session.scalars(select(MenuItem)).all()

        for item in items:
            self._item_meta[item.id] = {
                "store_id": item.store_id,
                "name": item.name,
                "price_cents": item.price_cents,
                "per_user_limit": item.per_user_limit,
                "is_flash_sale": item.is_flash_sale,
            }
            if self.redis is not None:
                pipe = self.redis.pipeline()
                pipe.set(self._stock_key(item.id), item.stock)
                if reset_purchase_records:
                    pipe.delete(self._bought_key(item.id))
                pipe.execute()
            else:
                self.fallback.set_stock(
                    item.id, item.stock, reset_bought=reset_purchase_records
                )
        return len(items)

    def get_redis_stock(self, item_id: int) -> int | None:
        if self.redis is not None:
            raw = self.redis.get(self._stock_key(item_id))
            return int(raw) if raw is not None else None
        return self.fallback.get_stock(item_id)

    def submit_order(
        self,
        *,
        user_id: str,
        item_id: int,
        quantity: int = 1,
        user_longitude: float = 115.8579,
        user_latitude: float = 28.6829,
        order_id: str | None = None,
    ) -> OrderSubmitResult:
        """
        高并发下单入口：单次 Lua 原子执行限购判断、扣减库存与写入异步 Stream。
        """
        meta = self._item_meta.get(item_id)
        if meta is None:
            return OrderSubmitResult(
                success=False,
                code="NOT_PREHEATED",
                message=f"菜品 {item_id} 不存在或尚未预热库存",
            )

        oid = order_id or f"SE-{uuid.uuid4().hex[:12].upper()}"
        store_id = int(meta["store_id"])
        unit_price = int(meta["price_cents"])
        limit = int(meta["per_user_limit"])

        if self._order_script is not None:
            res = self._order_script(
                keys=[self._stock_key(item_id), self._bought_key(item_id), self.stream_key],
                args=[
                    user_id,
                    str(quantity),
                    str(limit),
                    oid,
                    str(store_id),
                    str(item_id),
                    str(unit_price),
                    str(user_longitude),
                    str(user_latitude),
                ],
            )
            status_code = int(res[0])
            val = int(res[1])
            msg_id = str(res[2])
        else:
            status_code, val, msg_id = self.fallback.atomic_flash_sale(
                item_id=item_id,
                user_id=user_id,
                quantity=quantity,
                per_user_limit=limit,
                order_id=oid,
                store_id=store_id,
                unit_price_cents=unit_price,
                user_longitude=user_longitude,
                user_latitude=user_latitude,
                stream_key=self.stream_key,
            )

        if status_code == 1:
            return OrderSubmitResult(
                success=True,
                code="OK",
                message="下单请求已受理，正在异步创建订单",
                order_id=oid,
                stream_msg_id=msg_id,
                remaining_stock=val,
            )
        if status_code == -2:
            return OrderSubmitResult(
                success=False,
                code="LIMIT_EXCEEDED",
                message=f"超过单人限购上限（限购 {limit} 份，已购 {val} 份）",
            )
        if status_code == -3:
            return OrderSubmitResult(
                success=False,
                code="OUT_OF_STOCK",
                message="菜品已售罄或剩余库存不足",
                remaining_stock=val,
            )
        if status_code == -4:
            return OrderSubmitResult(
                success=False,
                code="INVALID_QUANTITY",
                message="购买数量必须为正整数",
            )
        return OrderSubmitResult(
            success=False,
            code="NOT_PREHEATED",
            message="菜品库存尚未预热",
        )

    def rollback_stock(self, *, order_id: str, item_id: int, user_id: str, quantity: int) -> bool:
        """幂等回滚 Redis 库存与限购计数（防止重复释放库存）。"""
        if self._rollback_script is not None:
            res = self._rollback_script(
                keys=[self._stock_key(item_id), self._bought_key(item_id), ROLLBACK_SET_KEY],
                args=[order_id, user_id, str(quantity)],
            )
            return int(res) == 1
        return (
            self.fallback.atomic_rollback(
                order_id=order_id, item_id=item_id, user_id=user_id, quantity=quantity
            )
            == 1
        )