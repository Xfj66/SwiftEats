import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select, update

from src.db.database import DatabaseManager
from src.db.models import MenuItem, Order, Rider, Store
from src.dispatch.lbs_dispatcher import AVG_EBIKE_KM_PER_MIN, RiderLBSDispatcher, haversine_km
from src.timeout.order_timeout import OrderTimeoutManager

TIMEOUT_VOUCHER_CENTS = 500


# ---------------- 工具 Pydantic 参数 Schema（同时驱动 Function Calling 导出与 Harness Self-Heal） ----------------
class GetOrderStatusInput(BaseModel):
    user_id: str = Field(..., min_length=1, description="下单用户 ID")
    order_id: str | None = Field(default=None, description="订单号，留空则查用户最近一笔订单")


class GetRiderDistanceInput(BaseModel):
    rider_id: int = Field(..., ge=1, description="骑手 ID")
    user_longitude: float = Field(..., ge=-180.0, le=180.0, description="用户收货经度")
    user_latitude: float = Field(..., ge=-90.0, le=90.0, description="用户收货纬度")


class IssueTimeoutVoucherInput(BaseModel):
    order_id: str = Field(..., min_length=3, description="超时订单号")
    overdue_minutes: int = Field(..., ge=15, description="核实后的超时分钟数，必须 >= 15 才允许发放超时券")


class ApproveDamageClaimInput(BaseModel):
    order_id: str = Field(..., min_length=3, description="申请理赔的订单号")
    loss_ratio: float = Field(..., gt=0.0, le=1.0, description="餐损赔付比例，必须在 (0, 1.0] 之间（如 0.5 或 1.0）")
    reason: str = Field(..., min_length=2, description="餐损原因说明，至少 2 个字符")


class CancelOrderInput(BaseModel):
    order_id: str = Field(..., min_length=3, description="待取消订单号")
    user_id: str = Field(..., min_length=1, description="用户 ID")


class RecommendMealsInput(BaseModel):
    preference: str = Field(default="", description="用户菜系或预算偏好关键词")


class EscalateHumanInput(BaseModel):
    category: Literal["CLM", "REF", "CS"] = Field(..., description="工单类型：CLM=高危理赔/食安，REF=配送中退单，CS=常规人工")
    reason: str = Field(..., min_length=2, description="转人工原因摘要")
    order_id: str | None = Field(default=None, description="关联订单号")


@dataclass
class RegisteredTool:
    name: str
    description: str
    args_schema: type[BaseModel]
    is_write_action: bool
    handler: Callable[[BaseModel], dict[str, Any]]


class SwiftEatsToolRegistry:
    """统一注册并管理 SwiftEats Agent 可调用的 7 个业务工具（支持 OpenAI Function Calling 协议导出）。"""

    def __init__(
        self,
        db: DatabaseManager,
        dispatcher: RiderLBSDispatcher,
        timeout_manager: OrderTimeoutManager,
    ) -> None:
        self.db = db
        self.dispatcher = dispatcher
        self.timeout_manager = timeout_manager
        self.tools: dict[str, RegisteredTool] = self._register_all()

    def _get_rider_coords(self, rider_id: int) -> tuple[float, float] | None:
        if self.dispatcher.redis is not None:
            try:
                pos_list = self.dispatcher.redis.geopos(self.dispatcher.geo_key, str(rider_id))
                if pos_list and pos_list[0] is not None:
                    return float(pos_list[0][0]), float(pos_list[0][1])
            except Exception:
                pass
        return self.dispatcher._fallback_coords.get(rider_id)

    def _handle_get_order_status(self, args: GetOrderStatusInput) -> dict[str, Any]:
        with self.db.get_session() as session:
            order: Order | None = None
            if args.order_id:
                order = session.get(Order, args.order_id)
            else:
                order = session.scalars(
                    select(Order)
                    .where(Order.user_id == args.user_id)
                    .order_by(Order.created_at.desc())
                    .limit(1)
                ).first()

            if order is None:
                return {"found": False, "message": "未查询到有效订单"}

            store = session.get(Store, order.store_id)
            item = session.get(MenuItem, order.item_id)
            rider = session.get(Rider, order.rider_id) if order.rider_id else None

            created_at = order.created_at
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            elapsed_min = max(0, int((datetime.now(timezone.utc) - created_at).total_seconds() // 60))
            overdue_min = max(0, elapsed_min - order.promised_minutes)

            return {
                "found": True,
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
                "user_longitude": order.user_longitude,
                "user_latitude": order.user_latitude,
                "promised_minutes": order.promised_minutes,
                "elapsed_minutes": elapsed_min,
                "overdue_minutes": overdue_min,
            }

    def _handle_get_rider_distance(self, args: GetRiderDistanceInput) -> dict[str, Any]:
        coords = self._get_rider_coords(args.rider_id)
        if coords is None:
            return {"found": False, "rider_id": args.rider_id, "distance_km": None}
        dist = round(haversine_km(coords[0], coords[1], args.user_longitude, args.user_latitude), 2)
        est_rem = max(3, int(round(dist / AVG_EBIKE_KM_PER_MIN)))
        return {
            "found": True,
            "rider_id": args.rider_id,
            "distance_km": dist,
            "eta_remaining_minutes": est_rem,
        }

    def _handle_issue_timeout_voucher(self, args: IssueTimeoutVoucherInput) -> dict[str, Any]:
        return {
            "issued": True,
            "order_id": args.order_id,
            "voucher_cents": TIMEOUT_VOUCHER_CENTS,
            "overdue_minutes": args.overdue_minutes,
            "note": f"已为超时 {args.overdue_minutes} 分钟订单发放 ¥{TIMEOUT_VOUCHER_CENTS/100:.2f} 无门槛超时赔付券并发送骑手语音加急提醒",
        }

    def _handle_approve_damage_claim(self, args: ApproveDamageClaimInput) -> dict[str, Any]:
        with self.db.get_session() as session:
            order = session.get(Order, args.order_id)
            if order is None:
                return {"approved": False, "error": f"订单 {args.order_id} 不存在"}
            comp_cents = max(300, int(round(order.total_cents * args.loss_ratio)))
            session.execute(update(Order).where(Order.id == args.order_id).values(status="REFUNDED"))
            session.commit()
            return {
                "approved": True,
                "order_id": args.order_id,
                "compensation_cents": comp_cents,
                "loss_ratio": args.loss_ratio,
                "reason": args.reason,
            }

    def _handle_cancel_order(self, args: CancelOrderInput) -> dict[str, Any]:
        with self.db.get_session() as session:
            order = session.get(Order, args.order_id)
            if order is None:
                return {"cancelled": False, "reason": "订单不存在"}
            status = order.status
            item_id = order.item_id
            qty = order.quantity
            total_cents = order.total_cents

        if status == "PENDING_PAY":
            self.timeout_manager.handle_order_timeout(
                {
                    "order_id": args.order_id,
                    "user_id": args.user_id,
                    "item_id": item_id,
                    "quantity": qty,
                }
            )
            return {
                "cancelled": True,
                "action": "AUTO_CANCEL_UNPAID",
                "refund_cents": 0,
                "message": "未支付订单已取消并同步释放双端库存与限购额度",
            }
        if status == "PAID":
            with self.db.get_session() as session:
                session.execute(
                    update(Order).where(Order.id == args.order_id, Order.status == "PAID").values(status="REFUNDED")
                )
                session.execute(
                    update(MenuItem).where(MenuItem.id == item_id).values(stock=MenuItem.stock + qty)
                )
                session.commit()
            self.timeout_manager.order_service.rollback_stock(
                order_id=args.order_id,
                item_id=item_id,
                user_id=args.user_id,
                quantity=qty,
            )
            return {
                "cancelled": True,
                "action": "AUTO_REFUND_PAID",
                "refund_cents": int(total_cents),
                "message": "已支付未派单订单已自动办理极速全额退款",
            }
        return {
            "cancelled": False,
            "action": "NEED_HUMAN_NEGOTIATION",
            "current_status": status,
            "message": f"订单处于 {status}（骑手已接单/配送中），无法自动取消，请转人工协商",
        }

    def _handle_recommend_meals(self, args: RecommendMealsInput) -> dict[str, Any]:
        with self.db.get_session() as session:
            flash_items = session.scalars(
                select(MenuItem).where(MenuItem.is_flash_sale.is_(True), MenuItem.stock > 0).limit(3)
            ).all()
            stores = session.scalars(select(Store).limit(3)).all()
        return {
            "preference": args.preference,
            "flash_items": [
                {
                    "name": i.name,
                    "price_cents": i.price_cents,
                    "stock": i.stock,
                    "per_user_limit": i.per_user_limit,
                }
                for i in flash_items
            ],
            "stores": [
                {"name": s.name, "category": s.category, "rating": s.rating, "avg_prep_minutes": s.avg_prep_minutes}
                for s in stores
            ],
        }

    def _handle_escalate_to_human(self, args: EscalateHumanInput) -> dict[str, Any]:
        ticket_id = f"{args.category}-{uuid.uuid4().hex[:6].upper()}"
        return {
            "escalated": True,
            "ticket_id": ticket_id,
            "category": args.category,
            "order_id": args.order_id,
            "reason": args.reason,
        }

    def _register_all(self) -> dict[str, RegisteredTool]:
        return {
            "get_order_status": RegisteredTool(
                name="get_order_status",
                description="查询用户订单状态、金额、门店、骑手、承诺时效与超时分钟数",
                args_schema=GetOrderStatusInput,
                is_write_action=False,
                handler=self._handle_get_order_status,  # type: ignore[arg-type]
            ),
            "get_rider_distance": RegisteredTool(
                name="get_rider_distance",
                description="基于 Redis Geo 计算骑手距用户的实时公里数与预计剩余送达分钟数",
                args_schema=GetRiderDistanceInput,
                is_write_action=False,
                handler=self._handle_get_rider_distance,  # type: ignore[arg-type]
            ),
            "issue_timeout_voucher": RegisteredTool(
                name="issue_timeout_voucher",
                description="为核实超时 >=15 分钟的订单发放 5 元无门槛超时赔付券并向骑手发送加急提醒",
                args_schema=IssueTimeoutVoucherInput,
                is_write_action=True,
                handler=self._handle_issue_timeout_voucher,  # type: ignore[arg-type]
            ),
            "approve_damage_claim": RegisteredTool(
                name="approve_damage_claim",
                description="为符合风控条件的常规餐损订单办理 50%-100% 自动理赔退款",
                args_schema=ApproveDamageClaimInput,
                is_write_action=True,
                handler=self._handle_approve_damage_claim,  # type: ignore[arg-type]
            ),
            "cancel_order": RegisteredTool(
                name="cancel_order",
                description="取消未支付或未派单的订单并回滚库存；已派单订单将返回需人工协商提示",
                args_schema=CancelOrderInput,
                is_write_action=True,
                handler=self._handle_cancel_order,  # type: ignore[arg-type]
            ),
            "recommend_meals": RegisteredTool(
                name="recommend_meals",
                description="检索当前高评分门店与午市限量秒杀套餐",
                args_schema=RecommendMealsInput,
                is_write_action=False,
                handler=self._handle_recommend_meals,  # type: ignore[arg-type]
            ),
            "escalate_to_human": RegisteredTool(
                name="escalate_to_human",
                description="生成高优人工工单并同步上下文轨迹（用于食安高危、大额索赔、高频风控、配送中退单或显式转人工）",
                args_schema=EscalateHumanInput,
                is_write_action=False,
                handler=self._handle_escalate_to_human,  # type: ignore[arg-type]
            ),
        }

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """
        导出标准 OpenAI / DeepSeek 兼容的 Function Calling `tools` JSON Schema 列表，
        可直接传入 `llm.bind_tools(registry.to_openai_tools())`。
        """
        specs: list[dict[str, Any]] = []
        for t in self.tools.values():
            raw_schema = t.args_schema.model_json_schema()
            # 清理冗余顶层 title，保持标准 JSON Schema 紧凑结构
            params: dict[str, Any] = {
                "type": raw_schema.get("type", "object"),
                "properties": raw_schema.get("properties", {}),
                "required": raw_schema.get("required", []),
                "additionalProperties": False,
            }
            if "$defs" in raw_schema:
                params["$defs"] = raw_schema["$defs"]

            specs.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": params,
                    },
                }
            )
        return specs

    @staticmethod
    def parse_openai_tool_call(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
        """
        统一解析 LangChain `AIMessage.tool_calls` 或原始 OpenAI `tool_calls` 对象，
        返回 (tool_name, args_dict, tool_call_id)。
        """
        call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        if "function" in tool_call and isinstance(tool_call["function"], dict):
            fn = tool_call["function"]
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", {})
        else:
            name = str(tool_call.get("name", ""))
            raw_args = tool_call.get("args", {})

        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw_malformed_json": raw_args}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            args = {}

        return name, args, call_id

    def format_schemas_for_prompt(self) -> str:
        lines: list[str] = []
        for t in self.tools.values():
            fields = ", ".join(
                f"{fname}: {finfo.description or ''}"
                for fname, finfo in t.args_schema.model_fields.items()
            )
            lines.append(f"- `{t.name}`（{'写操作' if t.is_write_action else '只读/转接'}）: {t.description} | 入参: {fields}")
        return "\n".join(lines)