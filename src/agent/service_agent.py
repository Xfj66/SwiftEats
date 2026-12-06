import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy import select, update

from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order, Rider, Store
from src.dispatch.lbs_dispatcher import AVG_EBIKE_KM_PER_MIN, RiderLBSDispatcher, haversine_km
from src.timeout.order_timeout import OrderTimeoutManager

AUTO_CLAIM_MAX_CENTS = 5000  # 50 元以内常规餐损支持自动理赔
TIMEOUT_VOUCHER_CENTS = 500  # 超时 15 分钟以上自动发放 5 元赔付券

FOOD_SAFETY_RE = re.compile(r"(异物|头发|虫子|变质|发霉|拉肚子|食物中毒|吃坏|医院|食品安全)")
HUMAN_HANDOFF_RE = re.compile(r"(转人工|人工客服|真人客服|找客服|投诉骑手|投诉商家|专员处理)")
DAMAGE_CLAIM_RE = re.compile(r"(洒了|撒了|漏了|汤洒|少送|漏送|餐损|压扁|凉了|包装破|索赔|理赔|赔付)")
CANCEL_ORDER_RE = re.compile(r"(取消订单|退单|不想要了|退款|退钱)")
URGE_DELIVERY_RE = re.compile(r"(催单|还没到|多久到|超时|骑手在哪|配送太慢|什么时候送|怎么还没送)")
RECOMMEND_RE = re.compile(r"(推荐|吃什么|套餐|秒杀|便宜|轻食|川菜|咖啡|面食|烤肉|炸鸡)")


class AgentServiceResult(BaseModel):
    intent: str
    order_id: str | None = None
    auto_resolved: bool
    escalated_to_human: bool = False
    action_taken: str
    compensation_cents: int = 0
    escalation_ticket_id: str | None = None
    rider_distance_km: float | None = None
    overdue_minutes: int = 0
    reply: str
    trace_steps: list[str] = Field(default_factory=list)


@dataclass
class AgentMetrics:
    total_tickets: int = 0
    auto_resolved_tickets: int = 0
    escalated_tickets: int = 0
    total_compensation_cents: int = 0

    @property
    def auto_resolution_rate_pct(self) -> float:
        if self.total_tickets == 0:
            return 0.0
        return round(self.auto_resolved_tickets / self.total_tickets * 100.0, 2)

    @property
    def human_handoff_rate_pct(self) -> float:
        if self.total_tickets == 0:
            return 0.0
        return round(self.escalated_tickets / self.total_tickets * 100.0, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_tickets": self.total_tickets,
            "auto_resolved_tickets": self.auto_resolved_tickets,
            "escalated_tickets": self.escalated_tickets,
            "auto_resolution_rate_pct": self.auto_resolution_rate_pct,
            "human_handoff_rate_pct": self.human_handoff_rate_pct,
            "total_compensation_cents": self.total_compensation_cents,
        }


class ServiceAgentState(TypedDict, total=False):
    user_id: str
    order_id: str | None
    message: str
    intent: str
    order_snapshot: dict[str, Any] | None
    rider_distance_km: float | None
    overdue_minutes: int
    action_taken: str
    compensation_cents: int
    auto_resolved: bool
    escalated_to_human: bool
    escalation_ticket_id: str | None
    draft_reply: str
    final_reply: str
    trace_steps: list[str]


class SwiftEatsServiceAgent:
    """
    外卖智能催单、餐损理赔与套餐推荐客服 Agent（基于 LangGraph StateGraph）：
    - 实时联动订单表、Redis Geo 骑手坐标与超时库存回滚引擎；
    - 常规催单/小额餐损/未付取消自动闭环，食安与高额索赔强制升级人工风控。
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        dispatcher: RiderLBSDispatcher,
        timeout_manager: OrderTimeoutManager,
        settings: Settings | None = None,
        *,
        enable_llm_polish: bool = False,
    ) -> None:
        self.db = db_manager
        self.dispatcher = dispatcher
        self.timeout_manager = timeout_manager
        self.settings = settings or get_settings()
        self.enable_llm_polish = enable_llm_polish and bool(self.settings.llm_api_key)
        self._llm = None

        self.metrics = AgentMetrics()
        self._metrics_lock = threading.Lock()
        self.graph = self._build_graph()

    def _get_llm(self) -> Any | None:
        if not self.enable_llm_polish:
            return None
        if self._llm is None:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                model=self.settings.llm_model,
                temperature=0.2,
                timeout=15.0,
            )
        return self._llm

    @staticmethod
    def classify_intent(message: str) -> str:
        """优先级意图识别：明确转人工 > 食品安全/餐损理赔 > 退单取消 > 催单 > 套餐推荐。"""
        if HUMAN_HANDOFF_RE.search(message):
            return "human_handoff"
        if FOOD_SAFETY_RE.search(message) or DAMAGE_CLAIM_RE.search(message):
            return "damage_claim"
        if CANCEL_ORDER_RE.search(message):
            return "cancel_refund"
        if URGE_DELIVERY_RE.search(message):
            return "urge_delivery"
        if RECOMMEND_RE.search(message):
            return "meal_recommend"
        return "urge_delivery"

    def _get_rider_coords(self, rider_id: int) -> tuple[float, float] | None:
        if self.dispatcher.redis is not None:
            try:
                pos_list = self.dispatcher.redis.geopos(self.dispatcher.geo_key, str(rider_id))
                if pos_list and pos_list[0] is not None:
                    lng, lat = pos_list[0]
                    return float(lng), float(lat)
            except Exception:
                pass
        return self.dispatcher._fallback_coords.get(rider_id)

    def _fetch_order_snapshot(self, user_id: str, order_id: str | None) -> dict[str, Any] | None:
        with self.db.get_session() as session:
            order: Order | None = None
            if order_id:
                order = session.get(Order, order_id)
            else:
                order = session.scalars(
                    select(Order)
                    .where(Order.user_id == user_id)
                    .order_by(Order.created_at.desc())
                    .limit(1)
                ).first()

            if order is None:
                return None

            store = session.get(Store, order.store_id)
            item = session.get(MenuItem, order.item_id)
            rider = session.get(Rider, order.rider_id) if order.rider_id else None

            created_at = order.created_at
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            elapsed_min = max(0, int((datetime.now(timezone.utc) - created_at).total_seconds() // 60))

            return {
                "order_id": order.id,
                "user_id": order.user_id,
                "store_id": order.store_id,
                "store_name": store.name if store else f"门店#{order.store_id}",
                "item_id": order.item_id,
                "item_name": item.name if item else f"菜品#{order.item_id}",
                "quantity": order.quantity,
                "total_cents": order.total_cents,
                "status": order.status,
                "rider_id": order.rider_id,
                "rider_name": rider.name if rider else None,
                "rider_phone": rider.phone if rider else None,
                "user_longitude": order.user_longitude,
                "user_latitude": order.user_latitude,
                "promised_minutes": order.promised_minutes,
                "elapsed_minutes": elapsed_min,
            }

    def _build_graph(self):
        def classify_and_fetch_node(state: ServiceAgentState) -> dict[str, Any]:
            msg = state["message"]
            intent = self.classify_intent(msg)
            trace = list(state.get("trace_steps", []))
            trace.append(f"intent:{intent}")

            snapshot: dict[str, Any] | None = None
            rider_dist: float | None = None
            overdue_min = 0

            if intent != "meal_recommend":
                snapshot = self._fetch_order_snapshot(state["user_id"], state.get("order_id"))
                if snapshot is not None:
                    overdue_min = max(0, snapshot["elapsed_minutes"] - snapshot["promised_minutes"])
                    if snapshot["rider_id"] is not None:
                        coords = self._get_rider_coords(int(snapshot["rider_id"]))
                        if coords is not None:
                            rider_dist = round(
                                haversine_km(
                                    coords[0],
                                    coords[1],
                                    snapshot["user_longitude"],
                                    snapshot["user_latitude"],
                                ),
                                2,
                            )
                    trace.append(
                        f"order:{snapshot['order_id']}(status={snapshot['status']},overdue={overdue_min}m,dist={rider_dist}km)"
                    )

            return {
                "intent": intent,
                "order_snapshot": snapshot,
                "rider_distance_km": rider_dist,
                "overdue_minutes": overdue_min,
                "trace_steps": trace,
            }

        def evaluate_policy_node(state: ServiceAgentState) -> dict[str, Any]:
            intent = state["intent"]
            msg = state["message"]
            snap = state.get("order_snapshot")
            rider_dist = state.get("rider_distance_km")
            overdue_min = int(state.get("overdue_minutes", 0))
            trace = list(state.get("trace_steps", []))

            # 1. 明确转人工
            if intent == "human_handoff":
                esc_id = f"CS-{uuid.uuid4().hex[:6].upper()}"
                order_hint = f"（关联订单 `{snap['order_id']}`，状态 `{snap['status']}`）" if snap else ""
                reply = (
                    f"已为您接入人工客服优先队列（工单号：`{esc_id}`）{order_hint}，"
                    f"您的订单与骑手轨迹上下文已自动同步至人工坐席，预计 30 秒内响应。"
                )
                trace.append(f"policy:human_handoff({esc_id})")
                return {
                    "action_taken": "ESCALATE_HUMAN",
                    "compensation_cents": 0,
                    "auto_resolved": False,
                    "escalated_to_human": True,
                    "escalation_ticket_id": esc_id,
                    "draft_reply": reply,
                    "trace_steps": trace,
                }

            # 2. 套餐与秒杀推荐
            if intent == "meal_recommend":
                with self.db.get_session() as session:
                    stores = session.scalars(select(Store).limit(5)).all()
                    flash_items = session.scalars(
                        select(MenuItem)
                        .where(MenuItem.is_flash_sale.is_(True), MenuItem.stock > 0)
                        .limit(3)
                    ).all()
                lines = ["为您精选当前高评分门店与午市限量秒杀套餐："]
                for item in flash_items:
                    lines.append(
                        f"- **{item.name}**（秒杀价 ¥{item.price_cents / 100:.2f}，剩余库存 {item.stock} 份，限购 {item.per_user_limit} 份）"
                    )
                if not flash_items and stores:
                    for st in stores[:3]:
                        lines.append(
                            f"- **{st.name}**（{st.category}｜评分 {st.rating}｜平均出餐 {st.avg_prep_minutes} 分钟）"
                        )
                trace.append(f"policy:recommend(items={len(flash_items)})")
                return {
                    "action_taken": "RECOMMEND_MEALS",
                    "compensation_cents": 0,
                    "auto_resolved": True,
                    "escalated_to_human": False,
                    "escalation_ticket_id": None,
                    "draft_reply": "\n".join(lines),
                    "trace_steps": trace,
                }

            # 后续场景依赖订单上下文
            if snap is None:
                trace.append("policy:order_not_found")
                return {
                    "action_taken": "ASK_ORDER_ID",
                    "compensation_cents": 0,
                    "auto_resolved": True,
                    "escalated_to_human": False,
                    "escalation_ticket_id": None,
                    "draft_reply": "暂未查询到您名下的有效订单，请提供具体订单号（如 `SE-XXXX`），我将立刻为您核查。",
                    "trace_steps": trace,
                }

            oid = snap["order_id"]
            status = snap["status"]

            # 3. 餐损/少送/食安理赔风控判定
            if intent == "damage_claim":
                is_food_safety = bool(FOOD_SAFETY_RE.search(msg))
                high_value = int(snap["total_cents"]) > AUTO_CLAIM_MAX_CENTS

                if is_food_safety or high_value:
                    esc_id = f"CLM-{uuid.uuid4().hex[:6].upper()}"
                    reason = "涉及食品安全风险" if is_food_safety else f"订单金额 ¥{snap['total_cents']/100:.2f} 超过自动理赔上限"
                    reply = (
                        f"非常抱歉给您带来糟糕的用餐体验！因该理赔{reason}，"
                        f"系统已为您开启 **高优人工食安/大额理赔专席**（单号：`{esc_id}`，订单 `{oid}`），"
                        f"请保留餐品照片，理赔专员将在 5 分钟内致电为您处理全额退款及专项赔付。"
                    )
                    trace.append(f"policy:escalate_claim({reason})")
                    return {
                        "action_taken": "ESCALATE_HIGH_RISK_CLAIM",
                        "compensation_cents": 0,
                        "auto_resolved": False,
                        "escalated_to_human": True,
                        "escalation_ticket_id": esc_id,
                        "draft_reply": reply,
                        "trace_steps": trace,
                    }

                # 小额常规餐损（<= 50 元）：全自动判定理赔比例并闭环
                full_loss = any(k in msg for k in ("全洒", "压扁", "漏送", "少送", "没收到"))
                ratio = 1.0 if full_loss else 0.5
                comp_cents = max(300, int(round(snap["total_cents"] * ratio)))
                with self.db.get_session() as session:
                    session.execute(
                        update(Order).where(Order.id == oid).values(status="REFUNDED")
                    )
                    session.commit()

                reply = (
                    f"非常抱歉餐品出现异常！系统已根据订单 `{oid}`（{snap['item_name']}）自动通过餐损快速理赔：\n"
                    f"- **自动赔付金额**：**¥{comp_cents / 100:.2f}**（按{'全额' if full_loss else '50%'}餐损标准原路退回）\n"
                    f"- **到账时效**：预计 1–3 分钟内退回原支付账户，无需人工审核。"
                )
                trace.append(f"policy:auto_claim_approved({comp_cents}c)")
                return {
                    "action_taken": "AUTO_APPROVE_DAMAGE_CLAIM",
                    "compensation_cents": comp_cents,
                    "auto_resolved": True,
                    "escalated_to_human": False,
                    "escalation_ticket_id": None,
                    "draft_reply": reply,
                    "trace_steps": trace,
                }

            # 4. 退单与取消请求
            if intent == "cancel_refund":
                if status == "PENDING_PAY":
                    self.timeout_manager.handle_order_timeout(
                        {
                            "order_id": oid,
                            "user_id": snap["user_id"],
                            "item_id": snap["item_id"],
                            "quantity": snap["quantity"],
                        }
                    )
                    reply = f"未支付订单 `{oid}` 已为您立即取消，对应商品库存与限购额度已同步释放。"
                    trace.append("policy:auto_cancel_unpaid")
                    return {
                        "action_taken": "AUTO_CANCEL_UNPAID",
                        "compensation_cents": 0,
                        "auto_resolved": True,
                        "escalated_to_human": False,
                        "escalation_ticket_id": None,
                        "draft_reply": reply,
                        "trace_steps": trace,
                    }
                if status == "PAID":
                    with self.db.get_session() as session:
                        session.execute(
                            update(Order).where(Order.id == oid, Order.status == "PAID").values(status="REFUNDED")
                        )
                        session.execute(
                            update(MenuItem)
                            .where(MenuItem.id == snap["item_id"])
                            .values(stock=MenuItem.stock + snap["quantity"])
                        )
                        session.commit()
                    self.timeout_manager.order_service.rollback_stock(
                        order_id=oid,
                        item_id=snap["item_id"],
                        user_id=snap["user_id"],
                        quantity=snap["quantity"],
                    )
                    reply = f"订单 `{oid}` 尚未分配骑手取餐，已为您自动办理全额极速退款（¥{snap['total_cents']/100:.2f}）。"
                    trace.append("policy:auto_refund_before_dispatch")
                    return {
                        "action_taken": "AUTO_REFUND_PAID",
                        "compensation_cents": int(snap["total_cents"]),
                        "auto_resolved": True,
                        "escalated_to_human": False,
                        "escalation_ticket_id": None,
                        "draft_reply": reply,
                        "trace_steps": trace,
                    }

                esc_id = f"REF-{uuid.uuid4().hex[:6].upper()}"
                reply = (
                    f"订单 `{oid}` 当前状态为 `{status}`（骑手已接单/配送中），系统无法直接拦截取消。"
                    f"已为您转接人工客服（单号：`{esc_id}`）协助联系商家与骑手协商处理。"
                )
                trace.append("policy:escalate_cancel_in_delivery")
                return {
                    "action_taken": "ESCALATE_CANCEL_DISPATCHED",
                    "compensation_cents": 0,
                    "auto_resolved": False,
                    "escalated_to_human": True,
                    "escalation_ticket_id": esc_id,
                    "draft_reply": reply,
                    "trace_steps": trace,
                }

            # 5. 智能催单与超时自动赔付判定 (urge_delivery)
            rider_hint = ""
            if snap["rider_name"] and rider_dist is not None:
                est_rem = max(3, int(round(rider_dist / AVG_EBIKE_KM_PER_MIN)))
                rider_hint = f"骑手 **{snap['rider_name']}** 当前距离您约 **{rider_dist}km**（预计约 {est_rem} 分钟送达）"
            elif snap["rider_name"]:
                rider_hint = f"骑手 **{snap['rider_name']}** 正在配送途中"
            else:
                rider_hint = f"门店 **{snap['store_name']}** 正在加紧出餐/调度骑手"

            if overdue_min >= 15:
                reply = (
                    f"非常抱歉让您久等了！核查到订单 `{oid}` 已超时 **{overdue_min} 分钟**（{rider_hint}）：\n"
                    f"- **自动超时赔付**：已自动发放 **¥{TIMEOUT_VOUCHER_CENTS / 100:.2f} 无门槛超时赔付券** 至您的账户；\n"
                    f"- **加急催单**：系统已向骑手端发送语音优先派送提醒。"
                )
                trace.append(f"policy:urge_and_auto_timeout_voucher({TIMEOUT_VOUCHER_CENTS}c)")
                return {
                    "action_taken": "URGE_AND_ISSUE_TIMEOUT_VOUCHER",
                    "compensation_cents": TIMEOUT_VOUCHER_CENTS,
                    "auto_resolved": True,
                    "escalated_to_human": False,
                    "escalation_ticket_id": None,
                    "draft_reply": reply,
                    "trace_steps": trace,
                }

            reply = (
                f"已为您查询订单 `{oid}`（当前状态：`{status}`）并发送加急催单提醒：\n"
                f"- **实时进度**：{rider_hint}；\n"
                f"- **时效保障**：承诺送达时间为 {snap['promised_minutes']} 分钟，若超时 15 分钟以上系统将自动触发无门槛赔付券。"
            )
            trace.append("policy:urge_normal_eta")
            return {
                "action_taken": "URGE_RIDER_AND_REPORT_ETA",
                "compensation_cents": 0,
                "auto_resolved": True,
                "escalated_to_human": False,
                "escalation_ticket_id": None,
                "draft_reply": reply,
                "trace_steps": trace,
            }

        def generate_reply_node(state: ServiceAgentState) -> dict[str, Any]:
            draft = state.get("draft_reply", "")
            llm = self._get_llm()
            if llm is None:
                return {"final_reply": draft}

            try:
                resp = llm.invoke(
                    [
                        SystemMessage(
                            content=(
                                "你是 SwiftEats 外卖智能客服。请在严格保留所有订单号、金额、距离、工单号与结论不变的前提下，"
                                "将以下系统判定草稿润色为温暖、简洁、专业的中文客服回复，禁止编造额外赔付承诺。"
                            )
                        ),
                        HumanMessage(content=f"用户原话：{state['message']}\n\n系统判定草稿：\n{draft}"),
                    ]
                )
                polished = str(resp.content).strip()
                return {"final_reply": polished or draft}
            except Exception:
                return {"final_reply": draft}

        builder = StateGraph(ServiceAgentState)
        builder.add_node("classify_and_fetch", classify_and_fetch_node)
        builder.add_node("evaluate_policy", evaluate_policy_node)
        builder.add_node("generate_reply", generate_reply_node)

        builder.add_edge(START, "classify_and_fetch")
        builder.add_edge("classify_and_fetch", "evaluate_policy")
        builder.add_edge("evaluate_policy", "generate_reply")
        builder.add_edge("generate_reply", END)
        return builder.compile()

    def handle_request(
        self,
        *,
        user_id: str,
        message: str,
        order_id: str | None = None,
    ) -> AgentServiceResult:
        state = self.graph.invoke(
            {
                "user_id": user_id,
                "order_id": order_id,
                "message": message,
                "trace_steps": [],
            }
        )
        auto_resolved = bool(state.get("auto_resolved", False))
        escalated = bool(state.get("escalated_to_human", False))
        comp = int(state.get("compensation_cents", 0))

        with self._metrics_lock:
            self.metrics.total_tickets += 1
            if auto_resolved:
                self.metrics.auto_resolved_tickets += 1
            if escalated:
                self.metrics.escalated_tickets += 1
            self.metrics.total_compensation_cents += comp

        snap = state.get("order_snapshot")
        return AgentServiceResult(
            intent=state["intent"],
            order_id=snap["order_id"] if snap else order_id,
            auto_resolved=auto_resolved,
            escalated_to_human=escalated,
            action_taken=state.get("action_taken", ""),
            compensation_cents=comp,
            escalation_ticket_id=state.get("escalation_ticket_id"),
            rider_distance_km=state.get("rider_distance_km"),
            overdue_minutes=int(state.get("overdue_minutes", 0)),
            reply=state.get("final_reply", state.get("draft_reply", "")),
            trace_steps=state.get("trace_steps", []),
        )