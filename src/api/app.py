from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import select

from src.agent.service_agent import SwiftEatsServiceAgent
from src.api.schemas import FlashSaleRequest, RiderLocationUpdate, ServiceChatRequest
from src.cache.multi_level_cache import StoreMenuCacheService
from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import Order, Store
from src.dispatch.lbs_dispatcher import RiderLBSDispatcher
from src.order.flash_sale_service import FlashSaleOrderService
from src.order.stream_consumer import OrderStreamConsumer
from src.timeout.order_timeout import OrderTimeoutManager


class SwiftEatsContainer:
    """集中持有全部后端业务组件，便于生命周期管理与单测注入。"""

    def __init__(
        self,
        settings: Settings,
        *,
        prefer_local_infra: bool = False,
        timeout_sec: float = 900.0,
        start_background_workers: bool = True,
    ) -> None:
        self.settings = settings
        self.db = DatabaseManager(settings, prefer_sqlite_memory=prefer_local_infra)
        self.db.seed_sample_data()

        self.cache = StoreMenuCacheService(
            self.db, settings, prefer_local_redis_fallback=prefer_local_infra
        )
        self.order_service = FlashSaleOrderService(
            self.db, settings, prefer_local_fallback=prefer_local_infra
        )
        self.consumer = OrderStreamConsumer(self.order_service, self.db)
        self.dispatcher = RiderLBSDispatcher(
            self.db, settings, prefer_local_fallback=prefer_local_infra
        )
        self.dispatcher.seed_rider_locations()

        self.timeout_mgr = OrderTimeoutManager(
            self.db,
            self.order_service,
            settings,
            default_timeout_sec=timeout_sec,
            prefer_local_fallback=prefer_local_infra,
        )
        self.timeout_mgr.bind_to_stream_consumer(self.consumer)

        memory_db_path = ":memory:" if prefer_local_infra else "data/swifteats_agent_memory.db"
        self.agent = SwiftEatsServiceAgent(
            self.db,
            self.dispatcher,
            self.timeout_mgr,
            settings,
            memory_db_path=memory_db_path,
            enable_llm_polish=bool(settings.llm_api_key),
        )

        if start_background_workers:
            self.consumer.start_background(poll_interval_sec=0.05)
            self.timeout_mgr.start_background(poll_interval_sec=0.2)

    def shutdown(self) -> None:
        self.consumer.stop_background()
        self.timeout_mgr.stop_background()


def create_app(
    *,
    settings: Settings | None = None,
    prefer_local_infra: bool = False,
    timeout_sec: float = 900.0,
    start_background_workers: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        container = SwiftEatsContainer(
            cfg,
            prefer_local_infra=prefer_local_infra,
            timeout_sec=timeout_sec,
            start_background_workers=start_background_workers,
        )
        app_instance.state.container = container
        try:
            yield
        finally:
            container.shutdown()

    app_instance = FastAPI(
        title="SwiftEats ReAct Service Agent & Food Delivery API",
        version="0.2.0",
        description="基于 LangGraph ReAct、Agent Harness 护栏与 SQLite 持久化记忆的外卖智能售后与履约调度系统",
        lifespan=lifespan,
    )

    def _c() -> SwiftEatsContainer:
        c = getattr(app_instance.state, "container", None)
        if c is None:
            raise HTTPException(status_code=503, detail="服务容器尚未就绪")
        return c

    @app_instance.get("/health")
    def health() -> dict[str, Any]:
        c = _c()
        return {
            "status": "ok",
            "app": cfg.app_name,
            "db_mode": c.db.db_mode,
            "cache_redis_mode": c.cache.redis_mode,
            "order_redis_mode": c.order_service.redis_mode,
            "geo_redis_mode": c.dispatcher.redis_mode,
            "mq_mode": c.timeout_mgr.mq_mode,
            "llm_polish_enabled": c.agent.enable_llm_polish,
            "agent_memory_db": c.agent.memory.db_path,
        }

    # ---------------- 1. 门店与多级缓存接口 ----------------
    @app_instance.get("/api/v1/stores")
    def list_stores() -> list[dict[str, Any]]:
        c = _c()
        with c.db.get_session() as session:
            stores = session.scalars(select(Store).order_by(Store.id)).all()
        return [
            {
                "id": s.id,
                "name": s.name,
                "category": s.category,
                "rating": s.rating,
                "delivery_fee_cents": s.delivery_fee_cents,
                "avg_prep_minutes": s.avg_prep_minutes,
                "longitude": s.longitude,
                "latitude": s.latitude,
            }
            for s in stores
        ]

    @app_instance.get("/api/v1/stores/{store_id}")
    def get_store_detail(store_id: int) -> dict[str, Any]:
        c = _c()
        data = c.cache.get_store_detail(store_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"门店 {store_id} 不存在")
        enriched = dict(data)
        enriched["menu_items"] = [
            {
                **m,
                "redis_stock": c.order_service.get_redis_stock(m["id"]),
            }
            for m in data["menu_items"]
        ]
        return enriched

    # ---------------- 2. 秒杀/下单与订单流转接口 ----------------
    @app_instance.post("/api/v1/orders/flash-sale")
    def submit_flash_sale_order(req: FlashSaleRequest) -> dict[str, Any]:
        c = _c()
        res = c.order_service.submit_order(
            user_id=req.user_id,
            item_id=req.item_id,
            quantity=req.quantity,
            user_longitude=req.user_longitude,
            user_latitude=req.user_latitude,
        )
        return res.model_dump()

    @app_instance.get("/api/v1/orders")
    def list_orders(
        user_id: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=100),
    ) -> list[dict[str, Any]]:
        c = _c()
        with c.db.get_session() as session:
            stmt = select(Order).order_by(Order.created_at.desc()).limit(limit)
            if user_id:
                stmt = stmt.where(Order.user_id == user_id)
            orders = session.scalars(stmt).all()
        return [
            {
                "id": o.id,
                "user_id": o.user_id,
                "store_id": o.store_id,
                "item_id": o.item_id,
                "quantity": o.quantity,
                "total_cents": o.total_cents,
                "status": o.status,
                "rider_id": o.rider_id,
                "promised_minutes": o.promised_minutes,
                "created_at": o.created_at.isoformat() if o.created_at else None,
            }
            for o in orders
        ]

    @app_instance.get("/api/v1/orders/{order_id}")
    def get_order(order_id: str) -> dict[str, Any]:
        c = _c()
        with c.db.get_session() as session:
            o = session.get(Order, order_id)
            if o is None:
                raise HTTPException(status_code=404, detail="订单不存在或正在异步落库中")
            return {
                "id": o.id,
                "user_id": o.user_id,
                "store_id": o.store_id,
                "item_id": o.item_id,
                "quantity": o.quantity,
                "total_cents": o.total_cents,
                "status": o.status,
                "rider_id": o.rider_id,
                "promised_minutes": o.promised_minutes,
            }

    @app_instance.post("/api/v1/orders/{order_id}/pay")
    def pay_order(order_id: str) -> dict[str, Any]:
        c = _c()
        c.consumer.consume_once(batch_size=50, block_ms=5)
        ok = c.timeout_mgr.pay_order(order_id)
        if not ok:
            raise HTTPException(status_code=400, detail="支付失败：订单不存在或状态非 PENDING_PAY")
        return {"order_id": order_id, "status": "PAID", "message": "支付成功"}

    @app_instance.post("/api/v1/orders/{order_id}/dispatch")
    def dispatch_order(
        order_id: str, radius_km: float = Query(default=3.0, ge=0.5, le=20.0)
    ) -> dict[str, Any]:
        c = _c()
        return c.dispatcher.dispatch_order(order_id, radius_km=radius_km).model_dump()

    @app_instance.post("/api/v1/orders/{order_id}/complete")
    def complete_order(order_id: str) -> dict[str, Any]:
        c = _c()
        ok = c.dispatcher.complete_delivery(order_id)
        if not ok:
            raise HTTPException(status_code=400, detail="签收失败：订单未处于已派单/配送中状态")
        return {"order_id": order_id, "status": "COMPLETED", "message": "已签收送达并释放骑手"}

    # ---------------- 3. 骑手 LBS 坐标与周边检索 ----------------
    @app_instance.post("/api/v1/riders/{rider_id}/location")
    def update_rider_location(rider_id: int, req: RiderLocationUpdate) -> dict[str, Any]:
        c = _c()
        c.dispatcher.update_rider_location(rider_id, req.longitude, req.latitude)
        return {"rider_id": rider_id, "longitude": req.longitude, "latitude": req.latitude}

    @app_instance.get("/api/v1/riders/nearby")
    def nearby_riders(
        longitude: float = Query(default=115.8021),
        latitude: float = Query(default=28.6612),
        radius_km: float = Query(default=3.0, ge=0.5, le=20.0),
        only_idle: bool = Query(default=True),
    ) -> list[dict[str, Any]]:
        c = _c()
        return [
            r.model_dump()
            for r in c.dispatcher.find_nearby_riders(
                longitude=longitude,
                latitude=latitude,
                radius_km=radius_km,
                only_idle=only_idle,
            )
        ]

    # ---------------- 4. 智能催单与餐损理赔客服 Agent ----------------
    @app_instance.post("/api/v1/agent/service")
    def customer_service_agent(req: ServiceChatRequest) -> dict[str, Any]:
        c = _c()
        c.consumer.consume_once(batch_size=50, block_ms=5)
        res = c.agent.handle_request(
            user_id=req.user_id,
            message=req.message,
            order_id=req.order_id,
            session_id=req.session_id,
        )
        return res.model_dump()

    @app_instance.get("/api/v1/agent/trace/{session_id}")
    def replay_agent_trace(session_id: str) -> dict[str, Any]:
        c = _c()
        return {
            "session_id": session_id,
            "turns": c.agent.memory.get_session_trace(session_id),
        }

    # ---------------- 5. 全链路可观测指标大盘 ----------------
    @app_instance.get("/api/v1/metrics")
    def system_metrics() -> dict[str, Any]:
        c = _c()
        return {
            "cache": c.cache.metrics.snapshot(),
            "stream_consumer": {
                **c.consumer.metrics.snapshot(),
                "pending_count": c.consumer.pending_count(),
            },
            "timeout_manager": c.timeout_mgr.metrics.snapshot(),
            "service_agent": {
                **c.agent.metrics.snapshot(),
                "harness": c.agent.harness.metrics.snapshot(),
                "memory": c.agent.memory.stats(),
            },
        }

    return app_instance


app = create_app()
