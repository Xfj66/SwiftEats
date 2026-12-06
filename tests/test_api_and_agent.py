from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import update

from src.api.app import create_app
from src.db.models import Order


def test_full_lifecycle_via_fastapi_and_smart_agent():
    """验证从门店多级缓存 -> 秒杀下单 -> 支付 -> 3km LBS派单 -> 智能催单/超时赔付 -> 食安风控升级完整闭环。"""
    app = create_app(prefer_local_infra=True, start_background_workers=False)

    with TestClient(app) as client:
        # 1. 健康探活
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # 2. 多级缓存读取门店与菜单（连查两次命中 L1）
        s1 = client.get("/api/v1/stores/1")
        s2 = client.get("/api/v1/stores/1")
        assert s1.status_code == 200 and s2.status_code == 200
        item_id = s1.json()["menu_items"][0]["id"]

        # 非法门店 ID 触发布隆过滤器拦截 -> 404
        assert client.get("/api/v1/stores/999999").status_code == 404

        # 3. Redis Lua 原子下单 + 支付 + 3km LBS 派单
        buy = client.post(
            "/api/v1/orders/flash-sale",
            json={"user_id": "api_u1", "item_id": item_id, "quantity": 1},
        )
        assert buy.status_code == 200
        oid = buy.json()["order_id"]
        assert buy.json()["success"] is True

        pay = client.post(f"/api/v1/orders/{oid}/pay")
        assert pay.status_code == 200 and pay.json()["status"] == "PAID"

        disp = client.post(f"/api/v1/orders/{oid}/dispatch")
        assert disp.status_code == 200
        assert disp.json()["success"] is True
        assert disp.json()["rider_id"] == 1

        # 4. 正常时效催单：自动播报骑手实时距离与 ETA，免转人工
        urge_ok = client.post(
            "/api/v1/agent/service",
            json={"user_id": "api_u1", "order_id": oid, "message": "我的外卖怎么还没到，帮我催一下骑手"},
        )
        assert urge_ok.status_code == 200
        u_data = urge_ok.json()
        assert u_data["auto_resolved"] is True
        assert u_data["rider_distance_km"] is not None
        assert u_data["compensation_cents"] == 0

        # 5. 将订单下单时间回拨 60 分钟模拟严重超时 -> 自动发放 5 元超时赔付券
        container = app.state.container
        with container.db.get_session() as session:
            session.execute(
                update(Order)
                .where(Order.id == oid)
                .values(created_at=datetime.now(timezone.utc) - timedelta(minutes=60))
            )
            session.commit()

        urge_late = client.post(
            "/api/v1/agent/service",
            json={"user_id": "api_u1", "order_id": oid, "message": "严重超时还没送到，我要催单！"},
        )
        assert urge_late.status_code == 200
        assert urge_late.json()["compensation_cents"] == 500
        assert urge_late.json()["auto_resolved"] is True

        # 6. 食品安全高危反馈 -> 强制风控升级人工，绝不自动敷衍闭环
        safety = client.post(
            "/api/v1/agent/service",
            json={"user_id": "api_u1", "order_id": oid, "message": "吃出异物和头发，怀疑食品安全问题！"},
        )
        assert safety.status_code == 200
        assert safety.json()["escalated_to_human"] is True
        assert safety.json()["escalation_ticket_id"].startswith("CLM-")

        # 7. 常规小额餐损 -> 自动理赔闭环
        damage = client.post(
            "/api/v1/agent/service",
            json={"user_id": "api_u1", "order_id": oid, "message": "包装破损汤全洒了，申请餐损理赔"},
        )
        assert damage.status_code == 200
        assert damage.json()["auto_resolved"] is True
        assert damage.json()["compensation_cents"] > 0

        # 8. 全链路监控大盘校验
        m = client.get("/api/v1/metrics").json()
        assert m["cache"]["l1_hits"] >= 1
        assert m["cache"]["bloom_blocks"] >= 1
        assert m["service_agent"]["total_tickets"] == 4