import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8001").rstrip("/")

st.set_page_config(
    page_title="SwiftEats 外卖高并发交易与智能调度控制台",
    page_icon="🛵",
    layout="wide",
)


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    r = httpx.get(f"{API_BASE_URL}{path}", params=params, timeout=5.0)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> Any:
    r = httpx.post(f"{API_BASE_URL}{path}", json=payload, params=params, timeout=15.0)
    r.raise_for_status()
    return r.json()


if "user_id" not in st.session_state:
    st.session_state.user_id = "demo_buyer_01"
if "cs_messages" not in st.session_state:
    st.session_state.cs_messages = []

# ---------------- 左侧栏：基础设施健康状态 + 全链路指标大盘 ----------------
with st.sidebar:
    st.title("🛵 SwiftEats 控制台")
    try:
        health = api_get("/health")
        st.success(
            f"后端在线｜DB: `{health['db_mode']}`\n\n"
            f"Redis: `{health['order_redis_mode']}`｜MQ: `{health['mq_mode']}`"
        )
    except Exception:
        st.error(f"后端未就绪：`{API_BASE_URL}`")
        st.stop()

    st.session_state.user_id = st.text_input("当前模拟买家 User ID", value=st.session_state.user_id)

    st.divider()
    st.subheader("实时工程指标")
    metrics = api_get("/api/v1/metrics")
    c_m = metrics["cache"]
    s_m = metrics["stream_consumer"]
    t_m = metrics["timeout_manager"]
    a_m = metrics["service_agent"]

    col1, col2 = st.columns(2)
    col1.metric("缓存命中率", f"{c_m['hit_rate_pct']}%")
    col2.metric("DB 回源次数", c_m["db_queries"])
    col1.metric("Stream 已落库", s_m["processed_orders"])
    col2.metric("超时关单回滚", t_m["cancelled_timeout_count"])
    col1.metric("客服自动解决率", f"{a_m['auto_resolution_rate_pct']}%")
    col2.metric("布隆防穿透拦截", c_m["bloom_blocks"])

    if st.button("🔄 刷新监控指标", use_container_width=True):
        st.rerun()

# ---------------- 主标签页 ----------------
tab_order, tab_lbs, tab_agent = st.tabs(
    ["🍔 门店缓存与秒杀下单", "🗺️ 订单履约与 3km LBS 调度", "🤖 智能催单与餐损理赔客服"]
)

with tab_order:
    stores = api_get("/api/v1/stores")
    store_opts = {f"#{s['id']} {s['name']}（{s['category']}）": s["id"] for s in stores}
    selected_label = st.selectbox("选择门店（读取 L1+L2 多级缓存）", list(store_opts.keys()))
    store_id = store_opts[selected_label]

    detail = api_get(f"/api/v1/stores/{store_id}")
    st.caption(
        f"评分 ⭐ {detail['rating']} ｜ 配送费 ¥{detail['delivery_fee_cents']/100:.2f} ｜ "
        f"平均出餐 {detail['avg_prep_minutes']} 分钟 ｜ 坐标 ({detail['longitude']}, {detail['latitude']})"
    )

    cols = st.columns(len(detail["menu_items"]))
    for col, item in zip(cols, detail["menu_items"]):
        with col:
            tag = "🔥 午市秒杀" if item["is_flash_sale"] else "🍽️ 经典常销"
            st.markdown(f"#### {tag} {item['name']}")
            st.write(f"价格：**¥{item['price_cents']/100:.2f}** ｜ 限购：{item['per_user_limit']} 份")
            st.write(f"Redis 实时库存：**{item['redis_stock']}**（DB 库存：{item['stock']}）")
            if st.button(f"⚡ 立即抢购 (#{item['id']})", key=f"buy_{item['id']}", use_container_width=True):
                res = api_post(
                    "/api/v1/orders/flash-sale",
                    {
                        "user_id": st.session_state.user_id,
                        "item_id": item["id"],
                        "quantity": 1,
                    },
                )
                if res["success"]:
                    st.success(f"下单成功！订单号：`{res['order_id']}`，Redis 剩余库存：`{res['remaining_stock']}`")
                else:
                    st.warning(f"拦截（{res['code']}）：{res['message']}")

with tab_lbs:
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("近期订单列表与全链路状态流转")
        orders = api_get("/api/v1/orders", {"limit": 15})
        if not orders:
            st.info("暂无订单，请先在左侧标签页下一单。")
        for o in orders:
            with st.container(border=True):
                st.markdown(
                    f"**订单 `{o['id']}`** ｜ 买家：`{o['user_id']}` ｜ 金额：¥{o['total_cents']/100:.2f} ｜ "
                    f"状态：**`{o['status']}`** ｜ 骑手：`{o['rider_id'] or '待指派'}`"
                )
                b1, b2, b3 = st.columns(3)
                if o["status"] == "PENDING_PAY":
                    if b1.button("💳 模拟支付", key=f"pay_{o['id']}", use_container_width=True):
                        api_post(f"/api/v1/orders/{o['id']}/pay")
                        st.toast(f"订单 {o['id']} 支付成功")
                        st.rerun()
                if o["status"] == "PAID":
                    if b2.button("🛵 3km 自动派单", key=f"disp_{o['id']}", use_container_width=True):
                        d_res = api_post(f"/api/v1/orders/{o['id']}/dispatch")
                        st.toast(d_res["message"])
                        st.rerun()
                if o["status"] in ("DISPATCHED", "DELIVERING"):
                    if b3.button("✅ 确认送达", key=f"done_{o['id']}", use_container_width=True):
                        api_post(f"/api/v1/orders/{o['id']}/complete")
                        st.toast(f"订单 {o['id']} 已送达并释放骑手")
                        st.rerun()

    with col_right:
        st.subheader("门店周边 3km 空闲骑手（Redis Geo）")
        radius = st.slider("检索半径 (km)", min_value=1.0, max_value=6.0, value=3.0, step=0.5)
        riders = api_get(
            "/api/v1/riders/nearby",
            {"longitude": 115.8021, "latitude": 28.6612, "radius_km": radius, "only_idle": False},
        )
        for r in riders:
            badge = "🟢 空闲" if r["status"] == "IDLE" else "🟠 忙碌"
            st.write(f"{badge} **#{r['rider_id']} {r['name']}** — 距店 **{r['distance_km']} km**（评分 {r['rating']}）")

with tab_agent:
    st.subheader("LangGraph 智能催单 / 餐损理赔 / 套餐推荐客服")
    my_orders = api_get("/api/v1/orders", {"user_id": st.session_state.user_id, "limit": 10})
    order_choices = ["自动匹配最近订单"] + [f"{o['id']} ({o['status']})" for o in my_orders]
    chosen = st.selectbox("绑定咨询订单", order_choices)
    bound_order_id = None if chosen == "自动匹配最近订单" else chosen.split(" ")[0]

    st.caption("快捷测试话术：`我的外卖怎么还没到，骑手在哪？` ｜ `汤全洒了包装破损，申请理赔` ｜ `吃出异物怀疑食品安全问题` ｜ `推荐一下今天的午市秒杀套餐`")

    for msg in st.session_state.cs_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                m = msg["meta"]
                st.caption(
                    f"意图: `{m['intent']}` ｜ 动作: `{m['action_taken']}` ｜ "
                    f"{'✅ 自动闭环' if m['auto_resolved'] else '🚨 已转人工 ' + str(m.get('escalation_ticket_id'))} ｜ "
                    f"自动赔付: ¥{m['compensation_cents']/100:.2f}"
                )

    if prompt := st.chat_input("请输入催单、餐损理赔、取消订单或套餐推荐问题..."):
        st.session_state.cs_messages.append({"role": "user", "content": prompt})
        res = api_post(
            "/api/v1/agent/service",
            {
                "user_id": st.session_state.user_id,
                "message": prompt,
                "order_id": bound_order_id,
            },
        )
        st.session_state.cs_messages.append(
            {"role": "assistant", "content": res["reply"], "meta": res}
        )
        st.rerun()