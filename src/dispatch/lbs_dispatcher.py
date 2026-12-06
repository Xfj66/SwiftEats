import math
import threading
from typing import Any

import redis
from pydantic import BaseModel
from sqlalchemy import select, update

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import Order, Rider, Store

RIDER_GEO_KEY = "swifteats:geo:riders"
AVG_EBIKE_KM_PER_MIN = 0.35  # 骑手电动车平均时速约 21 km/h


class NearbyRider(BaseModel):
    rider_id: int
    name: str
    phone: str
    status: str
    rating: float
    distance_km: float


class DispatchResult(BaseModel):
    success: bool
    code: str  # DISPATCHED / ALREADY_DISPATCHED / NO_IDLE_RIDER / INVALID_ORDER_STATUS / ORDER_NOT_FOUND
    message: str
    order_id: str
    rider_id: int | None = None
    rider_name: str | None = None
    distance_km: float | None = None
    eta_minutes: int | None = None


def haversine_km(lng1: float, lat1: float, lng2: float, lat2: float) -> float:
    """球面距离公式（单位：km），用于 ETA 估算及 Redis Geo 离线降级检索。"""
    rad = math.pi / 180.0
    dlat = (lat2 - lat1) * rad
    dlng = (lng2 - lng1) * rad
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1 * rad) * math.cos(lat2 * rad) * math.sin(dlng / 2) ** 2
    )
    return 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class RiderLBSDispatcher:
    """
    基于 Redis Geo 的实时骑手 LBS 调度服务：
    - 维护骑手实时坐标（GEOADD）与 3km 半径最近骑手查询（GEOSEARCH ASC）；
    - 通过 Redis 分布式锁 + 数据库乐观状态切换防止并发派单冲突。
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Settings | None = None,
        *,
        redis_client: redis.Redis | None = None,
        prefer_local_fallback: bool = False,
        geo_key: str = RIDER_GEO_KEY,
    ) -> None:
        self.db = db_manager
        self.settings = settings or get_settings()
        self.geo_key = geo_key

        self.redis, self.redis_mode = self._init_redis(
            redis_client=redis_client,
            prefer_fallback=prefer_local_fallback,
        )
        self._geo_lock = threading.RLock()
        self._fallback_coords: dict[int, tuple[float, float]] = {}
        # RLock：MySQL 生产环境仅用于保护单次派单写事务；SQLite 降级模式会复用该锁串行化整段派单
        self._dispatch_db_lock = threading.RLock()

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

    def update_rider_location(self, rider_id: int, longitude: float, latitude: float) -> None:
        """上报/更新骑手实时经纬度至 Redis Geo。"""
        if self.redis is not None:
            self.redis.geoadd(self.geo_key, [longitude, latitude, str(rider_id)])
        else:
            with self._geo_lock:
                self._fallback_coords[rider_id] = (longitude, latitude)

    def seed_rider_locations(self) -> int:
        """
        初始化 6 名默认骑手的初始经纬度（围绕 1 号旗舰店 115.8021, 28.6612 分布）：
        - 骑手 6 (BUSY) 距离仅 ~0.12km，用于验证自动跳过忙碌骑手；
        - 骑手 1~4 (IDLE) 分布在 0.35km ~ 2.4km（3km 圈内）；
        - 骑手 5 (IDLE) 位于 ~4.3km（超出 3km 半径，用于验证半径过滤）。
        """
        initial_coords = {
            1: (115.8050, 28.6625),  # ~0.32 km (IDLE - 3km内最近空闲)
            2: (115.8115, 28.6645),  # ~0.99 km (IDLE)
            3: (115.8180, 28.6680),  # ~1.73 km (IDLE)
            4: (115.8235, 28.6725),  # ~2.44 km (IDLE)
            5: (115.8430, 28.6760),  # ~4.32 km (IDLE - 3km外)
            6: (115.8030, 28.6618),  # ~0.11 km (BUSY - 虽最近但忙碌)
        }
        for rid, (lng, lat) in initial_coords.items():
            self.update_rider_location(rid, lng, lat)
        return len(initial_coords)

    def find_nearby_riders(
        self,
        *,
        longitude: float,
        latitude: float,
        radius_km: float = 3.0,
        only_idle: bool = True,
        limit: int = 20,
    ) -> list[NearbyRider]:
        """按经纬度半径检索由近到远的候选骑手列表。"""
        raw_hits: list[tuple[int, float]] = []
        if self.redis is not None:
            results = self.redis.geosearch(
                self.geo_key,
                longitude=longitude,
                latitude=latitude,
                radius=radius_km,
                unit="km",
                withdist=True,
                sort="ASC",
                count=limit,
            )
            for member, dist in results:
                raw_hits.append((int(member), float(dist)))
        else:
            with self._geo_lock:
                for rid, (r_lng, r_lat) in self._fallback_coords.items():
                    d = haversine_km(longitude, latitude, r_lng, r_lat)
                    if d <= radius_km:
                        raw_hits.append((rid, d))
            raw_hits.sort(key=lambda x: x[1])
            raw_hits = raw_hits[:limit]

        if not raw_hits:
            return []

        rider_ids = [rid for rid, _ in raw_hits]
        with self.db.get_session() as session:
            riders = session.scalars(select(Rider).where(Rider.id.in_(rider_ids))).all()
        rider_map = {r.id: r for r in riders}

        nearby: list[NearbyRider] = []
        for rid, dist in raw_hits:
            r = rider_map.get(rid)
            if r is None:
                continue
            if only_idle and r.status != "IDLE":
                continue
            nearby.append(
                NearbyRider(
                    rider_id=r.id,
                    name=r.name,
                    phone=r.phone,
                    status=r.status,
                    rating=r.rating,
                    distance_km=round(dist, 3),
                )
            )
        return nearby

    def _try_acquire_rider_lock(self, rider_id: int) -> bool:
        if self.redis is None:
            return True
        try:
            return bool(self.redis.set(f"swifteats:lock:rider:{rider_id}", "1", nx=True, ex=5))
        except Exception:
            return True

    def _release_rider_lock(self, rider_id: int) -> None:
        if self.redis is not None:
            try:
                self.redis.delete(f"swifteats:lock:rider:{rider_id}")
            except Exception:
                pass

    def dispatch_order(self, order_id: str, *, radius_km: float = 3.0) -> DispatchResult:
        """
        为已支付订单匹配门店周围 radius_km 内的最近空闲骑手并锁定派单。

        降级模式（无 Redis 分布式锁，SQLite StaticPool 多线程共享单一连接）下，
        线程间的 session.rollback() 会互相回滚对方未提交的写事务，因此必须用进
        程内 RLock 串行化整段派单；MySQL 生产路径保持并发。
        """
        if self.redis is None:
            with self._dispatch_db_lock:
                return self._dispatch_order_impl(order_id, radius_km=radius_km)
        return self._dispatch_order_impl(order_id, radius_km=radius_km)

    def _dispatch_order_impl(self, order_id: str, *, radius_km: float = 3.0) -> DispatchResult:
        with self.db.get_session() as session:
            order = session.get(Order, order_id)
            if order is None:
                return DispatchResult(
                    success=False,
                    code="ORDER_NOT_FOUND",
                    message=f"订单 {order_id} 不存在",
                    order_id=order_id,
                )
            if order.status in ("DISPATCHED", "DELIVERING") and order.rider_id is not None:
                rider = session.get(Rider, order.rider_id)
                return DispatchResult(
                    success=True,
                    code="ALREADY_DISPATCHED",
                    message="订单已分配骑手",
                    order_id=order_id,
                    rider_id=order.rider_id,
                    rider_name=rider.name if rider else None,
                    eta_minutes=order.promised_minutes,
                )
            if order.status != "PAID":
                return DispatchResult(
                    success=False,
                    code="INVALID_ORDER_STATUS",
                    message=f"订单当前状态为 {order.status}，仅已支付(PAID)订单可派单",
                    order_id=order_id,
                )
            store = session.get(Store, order.store_id)
            if store is None:
                return DispatchResult(
                    success=False,
                    code="ORDER_NOT_FOUND",
                    message="关联门店不存在",
                    order_id=order_id,
                )
            store_lng, store_lat = store.longitude, store.latitude
            prep_min = store.avg_prep_minutes
            user_lng, user_lat = order.user_longitude, order.user_latitude

        # 1. 通过 Redis Geo 召回门店周围 3km 内按距离升序排列的空闲骑手
        candidates = self.find_nearby_riders(
            longitude=store_lng,
            latitude=store_lat,
            radius_km=radius_km,
            only_idle=True,
        )
        if not candidates:
            return DispatchResult(
                success=False,
                code="NO_IDLE_RIDER",
                message=f"门店周边 {radius_km}km 内暂无空闲骑手，已进入待调度池",
                order_id=order_id,
            )

        delivery_dist_km = haversine_km(store_lng, store_lat, user_lng, user_lat)

        # 2. 按距离由近及远尝试加锁抢占空闲骑手（防多订单同时指派同一骑手）
        for cand in candidates:
            if not self._try_acquire_rider_lock(cand.rider_id):
                continue
            try:
                with self._dispatch_db_lock:
                    with self.db.get_session() as session:
                        # 乐观锁：仅当骑手仍为 IDLE 时抢占为 BUSY
                        r_res = session.execute(
                            update(Rider)
                            .where(Rider.id == cand.rider_id, Rider.status == "IDLE")
                            .values(status="BUSY")
                        )
                        if r_res.rowcount == 0:
                            session.rollback()
                            continue

                        eta_min = max(
                            15,
                            int(
                                math.ceil(
                                    prep_min + (cand.distance_km + delivery_dist_km) / AVG_EBIKE_KM_PER_MIN
                                )
                            ),
                        )

                        o_res = session.execute(
                            update(Order)
                            .where(Order.id == order_id, Order.status == "PAID")
                            .values(
                                status="DISPATCHED",
                                rider_id=cand.rider_id,
                                promised_minutes=eta_min,
                            )
                        )
                        if o_res.rowcount == 0:
                            session.rollback()
                            return DispatchResult(
                                success=False,
                                code="INVALID_ORDER_STATUS",
                                message="订单状态已变更，取消重复派单",
                                order_id=order_id,
                            )
                        session.commit()

                return DispatchResult(
                    success=True,
                    code="DISPATCHED",
                    message=f"已指派最近空闲骑手 {cand.name}（距店 {cand.distance_km}km），预计 {eta_min} 分钟送达",
                    order_id=order_id,
                    rider_id=cand.rider_id,
                    rider_name=cand.name,
                    distance_km=cand.distance_km,
                    eta_minutes=eta_min,
                )
            finally:
                self._release_rider_lock(cand.rider_id)

        return DispatchResult(
            success=False,
            code="NO_IDLE_RIDER",
            message="周边空闲骑手刚被其他订单占用，稍后自动重试派单",
            order_id=order_id,
        )

    def complete_delivery(self, order_id: str) -> bool:
        """订单送达签收：订单流转为 COMPLETED，同步释放骑手恢复为 IDLE。"""
        with self._dispatch_db_lock:
            with self.db.get_session() as session:
                order = session.get(Order, order_id)
                if order is None or order.status not in ("DISPATCHED", "DELIVERING"):
                    return False
                order.status = "COMPLETED"
                if order.rider_id is not None:
                    session.execute(
                        update(Rider).where(Rider.id == order.rider_id).values(status="IDLE")
                    )
                session.commit()
                return True