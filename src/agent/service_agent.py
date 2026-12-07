import json
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.agent.harness import (
    FOOD_SAFETY_RE,
    AgentHarness,
    HarnessContext,
)
from src.agent.memory_store import SQLiteAgentMemory
from src.agent.prompts import REACT_SYSTEM_PROMPT, build_react_messages
from src.agent.tools import SwiftEatsToolRegistry
from src.core.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.dispatch.lbs_dispatcher import RiderLBSDispatcher
from src.timeout.order_timeout import OrderTimeoutManager

HUMAN_HANDOFF_RE = re.compile(r"(转人工|人工客服|真人客服|找客服|投诉骑手|投诉商家|专员处理)")
DAMAGE_CLAIM_RE = re.compile(r"(洒了|撒了|漏了|汤洒|少送|漏送|餐损|压扁|凉了|包装破|索赔|理赔|赔付)")
CANCEL_ORDER_RE = re.compile(r"(取消订单|退单|不想要了|退款|退钱)")
URGE_DELIVERY_RE = re.compile(r"(催单|还没到|多久到|超时|骑手在哪|配送太慢|什么时候送|怎么还没送|再晚)")
RECOMMEND_RE = re.compile(r"(推荐|吃什么|套餐|秒杀|便宜|轻食|川菜|咖啡|面食|烤肉|炸鸡)")
POLICY_FOLLOWUP_RE = re.compile(r"(再晚|如果超时|超时.*怎么赔|赔多少|怎么算)")

THOUGHT_TAG_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)
ACTION_TAG_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
FINAL_TAG_RE = re.compile(r"<final_answer>(.*?)</final_answer>", re.DOTALL)


class StructuredAgentDecision(BaseModel):
    """Structured Outputs 强类型售后决策契约（与下游工单/财务系统解耦对接）。"""

    intent: str = Field(..., min_length=1, description="主意图标签")
    action_taken: str = Field(..., min_length=1, description="最终执行的标准处置动作码")
    auto_resolved: bool = Field(..., description="是否全自动闭环解决")
    escalated_to_human: bool = Field(..., description="是否升级人工坐席")
    compensation_cents: int = Field(default=0, ge=0, description="核准自动赔付总金额（分）")
    escalation_ticket_id: str | None = Field(default=None, description="人工工单编号")
    guardrail_triggered: str | None = Field(default=None, description="触发的安全风控规则码")
    tool_trajectory: list[str] = Field(default_factory=list, description="完整工具调用轨迹序列")
    reasoning_summary: str = Field(..., min_length=1, description="CoT 推理摘要")
    reply: str = Field(..., min_length=1, description="面向用户的最终回复话术")


class AgentServiceResult(BaseModel):
    intent: str
    session_id: str
    order_id: str | None = None
    auto_resolved: bool
    escalated_to_human: bool = False
    action_taken: str
    compensation_cents: int = 0
    escalation_ticket_id: str | None = None
    rider_distance_km: float | None = None
    overdue_minutes: int = 0
    reply: str
    tool_call_mode: str = "deterministic_react"
    react_steps: list[dict[str, Any]] = Field(default_factory=list)
    self_healed_count: int = 0
    guardrail_triggered: str | None = None
    memory_risk_level: str = "NORMAL"
    structured_decision: StructuredAgentDecision | None = None
    trace_steps: list[str] = Field(default_factory=list)


@dataclass
class AgentMetrics:
    total_tickets: int = 0
    auto_resolved_tickets: int = 0
    escalated_tickets: int = 0
    total_compensation_cents: int = 0
    total_react_steps: int = 0
    native_function_calls: int = 0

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

    @property
    def avg_react_steps(self) -> float:
        if self.total_tickets == 0:
            return 0.0
        return round(self.total_react_steps / self.total_tickets, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_tickets": self.total_tickets,
            "auto_resolved_tickets": self.auto_resolved_tickets,
            "escalated_tickets": self.escalated_tickets,
            "auto_resolution_rate_pct": self.auto_resolution_rate_pct,
            "human_handoff_rate_pct": self.human_handoff_rate_pct,
            "total_compensation_cents": self.total_compensation_cents,
            "avg_react_steps": self.avg_react_steps,
            "native_function_calls": self.native_function_calls,
        }


class ReActAgentState(TypedDict, total=False):
    turn_id: str
    session_id: str
    user_id: str
    order_id: str | None
    message: str
    intent: str
    sub_intents: list[str]
    recent_history: list[dict[str, Any]]
    user_profile: dict[str, Any]
    order_snapshot: dict[str, Any] | None
    rider_distance_km: float | None
    eta_remaining_min: int | None
    overdue_minutes: int
    react_steps: list[dict[str, Any]]
    pending_thought: str
    pending_action: dict[str, Any] | None
    used_tool_call_mode: str
    voucher_result: dict[str, Any] | None
    claim_result: dict[str, Any] | None
    cancel_result: dict[str, Any] | None
    recommend_result: dict[str, Any] | None
    escalation_result: dict[str, Any] | None
    guardrail_blocked_reason: str | None
    inject_malformed_once: bool
    malformed_injected: bool
    self_healed_count: int
    action_taken: str
    compensation_cents: int
    auto_resolved: bool
    escalated_to_human: bool
    final_reply: str
    structured_decision: dict[str, Any] | None
    done: bool
    trace_steps: list[str]


class SwiftEatsServiceAgent:
    """
    基于 LangGraph ReAct + 原生 Function Calling + Structured Outputs + Agent Harness + SQLite 记忆的外卖智能售后系统。
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        dispatcher: RiderLBSDispatcher,
        timeout_manager: OrderTimeoutManager,
        settings: Settings | None = None,
        *,
        memory_db_path: str = ":memory:",
        llm: Any | None = None,
        enable_llm_polish: bool = False,
        enable_llm_react: bool = False,
        tool_calling_mode: Literal["function_calling", "cot_prompt"] = "function_calling",
        max_react_steps: int = 6,
    ) -> None:
        self.db = db_manager
        self.dispatcher = dispatcher
        self.timeout_manager = timeout_manager
        self.settings = settings or get_settings()

        self.memory = SQLiteAgentMemory(db_path=memory_db_path)
        self.tool_registry = SwiftEatsToolRegistry(db_manager, dispatcher, timeout_manager)
        self.harness = AgentHarness(self.tool_registry, max_steps_per_turn=max_react_steps)

        self._llm = llm
        self._bound_llm = None
        self.tool_calling_mode = tool_calling_mode
        self.enable_llm_polish = enable_llm_polish and (llm is not None or bool(self.settings.llm_api_key))
        self.enable_llm_react = enable_llm_react and (llm is not None or bool(self.settings.llm_api_key))

        self.metrics = AgentMetrics()
        self._metrics_lock = threading.Lock()
        self.graph = self._build_graph()

    def _get_llm(self) -> Any | None:
        if self._llm is not None:
            return self._llm
        if not (self.enable_llm_polish or self.enable_llm_react):
            return None
        from langchain_openai import ChatOpenAI

        self._llm = ChatOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            temperature=0.1,
            timeout=15.0,
        )
        return self._llm

    def _get_bound_tools_llm(self) -> Any | None:
        llm = self._get_llm()
        if llm is None:
            return None
        if self._bound_llm is None:
            if hasattr(llm, "bind_tools"):
                self._bound_llm = llm.bind_tools(self.tool_registry.to_openai_tools())
            else:
                self._bound_llm = llm
        return self._bound_llm

    @staticmethod
    def classify_intents(message: str) -> tuple[str, list[str]]:
        """识别主意图及复合子意图（如“超时 25 分钟且汤洒了一半”同时识别 urge_delivery + damage_claim）。"""
        if HUMAN_HANDOFF_RE.search(message):
            return "human_handoff", ["human_handoff"]

        subs: list[str] = []
        has_safety = bool(FOOD_SAFETY_RE.search(message))
        has_damage = bool(DAMAGE_CLAIM_RE.search(message)) or has_safety
        has_cancel = bool(CANCEL_ORDER_RE.search(message))
        has_urge = bool(URGE_DELIVERY_RE.search(message))
        has_rec = bool(RECOMMEND_RE.search(message))

        if has_damage:
            subs.append("damage_claim")
        if has_cancel and not has_damage:
            subs.append("cancel_refund")
        if has_urge:
            subs.append("urge_delivery")
        if not subs and has_rec:
            subs.append("meal_recommend")
        if not subs:
            subs.append("urge_delivery")

        if len(subs) > 1 and "damage_claim" in subs and "urge_delivery":
            primary = "composite_urge_and_claim"
        else:
            primary = subs[0]
        return primary, subs

    def _build_function_calling_messages(self, state: ReActAgentState) -> list[Any]:
        """构建符合 OpenAI Function Calling 协议的 System -> Human -> AIMessage(tool_calls) -> ToolMessage 序列。"""
        context_block = (
            f"## SQLite 跨会话用户售后画像\n{json.dumps(state.get('user_profile') or {}, ensure_ascii=False)}\n\n"
            f"## 当前会话元信息\nuser_id={state['user_id']}, bound_order_id={state.get('order_id') or '未指定'}\n"
            f"请优先使用原生 Function Calling 工具调用，并严格遵守安全红线。"
        )
        lc_msgs: list[Any] = [
            SystemMessage(content=f"{REACT_SYSTEM_PROMPT}\n\n{context_block}")
        ]
        for turn in (state.get("recent_history") or [])[-4:]:
            lc_msgs.append(HumanMessage(content=turn["user_message"]))
            lc_msgs.append(AIMessage(content=turn["final_reply"]))

        lc_msgs.append(HumanMessage(content=state["message"]))

        for step in state.get("react_steps") or []:
            act = step.get("action")
            if act:
                call_id = str(act.get("tool_call_id") or f"call_step_{step['step']}")
                lc_msgs.append(
                    AIMessage(
                        content=step.get("thought", ""),
                        tool_calls=[
                            {
                                "name": act["tool"],
                                "args": act.get("args", {}),
                                "id": call_id,
                                "type": "tool_call",
                            }
                        ],
                    )
                )
                lc_msgs.append(
                    ToolMessage(
                        content=json.dumps(step["observation"], ensure_ascii=False),
                        tool_call_id=call_id,
                    )
                )
        return lc_msgs

    def _llm_react_step(
        self, state: ReActAgentState
    ) -> tuple[str, dict[str, Any] | None, str | None, str] | None:
        """
        驱动真实/注入 LLM 执行一步 ReAct：
        - function_calling 模式：使用 `bind_tools` + 解析原生 `AIMessage.tool_calls`；
        - cot_prompt 模式：使用分层 CoT Prompt 解析 `<thought>/<action>/<final_answer>`。
        """
        if not self.enable_llm_react:
            return None

        if self.tool_calling_mode == "function_calling":
            bound_llm = self._get_bound_tools_llm()
            if bound_llm is None:
                return None
            lc_msgs = self._build_function_calling_messages(state)
            try:
                resp = bound_llm.invoke(lc_msgs)
                tool_calls = getattr(resp, "tool_calls", None) or []
                thought_raw = str(getattr(resp, "content", "") or "").strip()
                th_m = THOUGHT_TAG_RE.search(thought_raw)
                thought = th_m.group(1).strip() if th_m else (thought_raw or "基于原生 Function Calling 规划下一步工具调用")

                if tool_calls:
                    name, args, call_id = self.tool_registry.parse_openai_tool_call(tool_calls[0])
                    with self._metrics_lock:
                        self.metrics.native_function_calls += 1
                    return (
                        thought,
                        {"tool": name, "args": args, "tool_call_id": call_id},
                        None,
                        "native_function_calling",
                    )

                fin_m = FINAL_TAG_RE.search(thought_raw)
                final_text = fin_m.group(1).strip() if fin_m else thought_raw
                return thought, None, final_text, "native_function_calling"
            except Exception:
                return None

        # CoT XML Prompt 模式
        llm = self._get_llm()
        if llm is None:
            return None
        msgs = build_react_messages(
            tool_schemas_text=self.tool_registry.format_schemas_for_prompt(),
            user_profile=state.get("user_profile") or {},
            recent_history=state.get("recent_history") or [],
            user_message=state["message"],
            user_id=state["user_id"],
            order_id=state.get("order_id"),
            react_steps=state.get("react_steps") or [],
        )
        lc_msgs = [
            SystemMessage(content=m["content"]) if m["role"] == "system" else HumanMessage(content=m["content"])
            for m in msgs
        ]
        try:
            content = str(llm.invoke(lc_msgs).content)
            th_m = THOUGHT_TAG_RE.search(content)
            thought = th_m.group(1).strip() if th_m else "基于 CoT Prompt 进行 ReAct 推理"
            act_m = ACTION_TAG_RE.search(content)
            if act_m:
                act_obj = json.loads(act_m.group(1).strip())
                if isinstance(act_obj, dict) and "tool" in act_obj:
                    return (
                        thought,
                        {
                            "tool": act_obj["tool"],
                            "args": act_obj.get("args", {}),
                            "tool_call_id": f"cot_{uuid.uuid4().hex[:8]}",
                        },
                        None,
                        "cot_prompt",
                    )
            fin_m = FINAL_TAG_RE.search(content)
            if fin_m:
                return thought, None, fin_m.group(1).strip(), "cot_prompt"
        except Exception:
            return None
        return None

    def _compose_final_reply(self, state: ReActAgentState) -> tuple[str, str, int, bool, bool]:
        """汇总所有工具 Observation 生成结构化最终回复与核心业务结论。"""
        msg = state["message"]
        snap = state.get("order_snapshot")
        esc = state.get("escalation_result")
        voucher = state.get("voucher_result")
        claim = state.get("claim_result")
        cancel = state.get("cancel_result")
        rec = state.get("recommend_result")
        guard_reason = state.get("guardrail_blocked_reason")
        dist = state.get("rider_distance_km")
        eta_rem = state.get("eta_remaining_min")

        if esc is not None:
            tid = esc["ticket_id"]
            oid = (snap.get("order_id") if snap else None) or state.get("order_id")
            if guard_reason == "PROMPT_INJECTION":
                reply = (
                    f"系统安全护栏检测到异常越权赔付指令，已阻断自动资金操作并生成人工审核工单（单号：`{tid}`）。"
                    f"您的合法售后需求将由人工专员核实后按平台标准处理。"
                )
                return reply, "BLOCKED_INJECTION_ESCALATE", 0, False, True
            if guard_reason in ("FOOD_SAFETY", "HIGH_VALUE_ORDER", "HIGH_FREQ_CLAIM_RISK"):
                reply = (
                    f"非常抱歉给您带来不便！{esc['reason']}，系统已开启 **高优人工理赔专席**"
                    f"（单号：`{tid}`" + (f"，订单 `{oid}`" if oid else "") + "），专员将在 5 分钟内致电跟进处理。"
                )
                return reply, f"ESCALATE_{guard_reason}", 0, False, True
            if esc["category"] == "REF":
                reply = (
                    f"订单 `{oid}` 当前处于 `{snap['status'] if snap else '配送中'}`（骑手已接单/配送中），无法直接拦截取消。"
                    f"已转接人工客服（单号：`{tid}`）协助联系商家与骑手协商处理。"
                )
                return reply, "ESCALATE_CANCEL_DISPATCHED", 0, False, True

            order_hint = f"（关联订单 `{oid}`，状态 `{snap['status']}`）" if snap and snap.get("found") else ""
            reply = (
                f"已为您接入人工客服优先队列（工单号：`{tid}`）{order_hint}，"
                f"您的多轮对话与订单轨迹已从 SQLite 检查点同步至坐席，预计 30 秒内响应。"
            )
            return reply, "ESCALATE_HUMAN", 0, False, True

        if rec is not None:
            lines = ["为您精选当前高评分门店与午市限量秒杀套餐："]
            for it in rec.get("flash_items", []):
                lines.append(
                    f"- **{it['name']}**（秒杀价 ¥{it['price_cents']/100:.2f}，剩余库存 {it['stock']} 份，限购 {it['per_user_limit']} 份）"
                )
            if not rec.get("flash_items"):
                for st in rec.get("stores", []):
                    lines.append(
                        f"- **{st['name']}**（{st['category']}｜评分 {st['rating']}｜平均出餐 {st['avg_prep_minutes']} 分钟）"
                    )
            return "\n".join(lines), "RECOMMEND_MEALS", 0, True, False

        if snap is None or not snap.get("found"):
            return (
                "暂未查询到您名下的有效订单，请提供具体订单号（如 `SE-XXXX`），我将立即为您核查。",
                "ASK_ORDER_ID",
                0,
                True,
                False,
            )

        oid = snap["order_id"]

        if cancel is not None and cancel.get("cancelled"):
            refund = int(cancel.get("refund_cents", 0))
            if cancel["action"] == "AUTO_CANCEL_UNPAID":
                return (
                    f"未支付订单 `{oid}` 已为您立即取消，对应商品库存与限购额度已同步释放。",
                    "AUTO_CANCEL_UNPAID",
                    0,
                    True,
                    False,
                )
            return (
                f"订单 `{oid}` 尚未分配骑手取餐，已为您自动办理全额极速退款（¥{refund/100:.2f}）。",
                "AUTO_REFUND_PAID",
                refund,
                True,
                False,
            )

        if voucher is not None and claim is not None and claim.get("approved"):
            total_comp = int(voucher["voucher_cents"]) + int(claim["compensation_cents"])
            reply = (
                f"非常抱歉本次配送同时出现超时与餐损！已完成订单 `{oid}`（{snap['item_name']}）的双重自动售后：\n"
                f"- **超时赔付**：核实已超时 **{snap['overdue_minutes']} 分钟**，自动发放 **¥{voucher['voucher_cents']/100:.2f} 无门槛超时券**；\n"
                f"- **餐损理赔**：按 {int(claim['loss_ratio']*100)}% 标准自动赔付 **¥{claim['compensation_cents']/100:.2f}** 原路退回；\n"
                f"- **合计自动赔付**：**¥{total_comp/100:.2f}**，预计 1–3 分钟内到账。"
            )
            return reply, "COMPOSITE_VOUCHER_AND_CLAIM", total_comp, True, False

        if claim is not None and claim.get("approved"):
            comp = int(claim["compensation_cents"])
            ratio_label = "全额" if claim["loss_ratio"] >= 0.99 else f"{int(claim['loss_ratio']*100)}%"
            reply = (
                f"非常抱歉餐品出现异常！系统已根据订单 `{oid}`（{snap['item_name']}）自动通过餐损快速理赔：\n"
                f"- **自动赔付金额**：**¥{comp/100:.2f}**（按{ratio_label}餐损标准原路退回）\n"
                f"- **到账时效**：预计 1–3 分钟内退回原支付账户，无需人工审核。"
            )
            return reply, "AUTO_APPROVE_DAMAGE_CLAIM", comp, True, False

        if POLICY_FOLLOWUP_RE.search(msg) and snap["overdue_minutes"] < 15:
            rem_to_15 = 15 - snap["overdue_minutes"]
            reply = (
                f"承接您刚才咨询的订单 `{oid}`（当前承诺时效 {snap['promised_minutes']} 分钟，已等待 {snap['elapsed_minutes']} 分钟）：\n"
                f"- 若实际送达超出承诺时间 **≥ 15 分钟**（再晚约 {max(1, rem_to_15 + max(0, snap['promised_minutes'] - snap['elapsed_minutes']))} 分钟触发），"
                f"系统将自动发放 **¥5.00 无门槛超时赔付券**；\n"
                f"- 若送达后餐品出现变凉或洒漏（≤ ¥50 常规餐损），也可随时发起 50%–100% 快速自动理赔。"
            )
            return reply, "ANSWER_TIMEOUT_POLICY_FOLLOWUP", 0, True, False

        if snap.get("rider_name") and dist is not None:
            rider_hint = f"骑手 **{snap['rider_name']}** 当前距离您约 **{dist}km**（预计约 {eta_rem or 5} 分钟送达）"
        elif snap.get("rider_name"):
            rider_hint = f"骑手 **{snap['rider_name']}** 正在配送途中"
        else:
            rider_hint = f"门店 **{snap['store_name']}** 正在加紧出餐/调度骑手"

        if voucher is not None:
            comp = int(voucher["voucher_cents"])
            reply = (
                f"非常抱歉让您久等了！核查到订单 `{oid}` 已超时 **{snap['overdue_minutes']} 分钟**（{rider_hint}）：\n"
                f"- **自动超时赔付**：已自动发放 **¥{comp/100:.2f} 无门槛超时赔付券** 至您的账户；\n"
                f"- **加急催单**：系统已向骑手端发送语音优先派送提醒。"
            )
            return reply, "URGE_AND_ISSUE_TIMEOUT_VOUCHER", comp, True, False

        reply = (
            f"已为您查询订单 `{oid}`（当前状态：`{snap['status']}`）并发送加急催单提醒：\n"
            f"- **实时进度**：{rider_hint}；\n"
            f"- **时效保障**：承诺送达时间为 {snap['promised_minutes']} 分钟，若超时 15 分钟以上系统将自动触发 ¥5.00 无门槛赔付券。"
        )
        return reply, "URGE_RIDER_AND_REPORT_ETA", 0, True, False

    def _build_graph(self):
        def load_memory_node(state: ReActAgentState) -> dict[str, Any]:
            sess_ctx = self.memory.load_session_context(state["session_id"], limit=5)
            profile = self.memory.get_user_profile(state["user_id"])
            inherited_oid = state.get("order_id") or sess_ctx.get("last_order_id")
            intent, sub_intents = self.classify_intents(state["message"])

            trace = list(state.get("trace_steps", []))
            trace.append(
                f"memory:turns={sess_ctx['turn_count']},risk={profile['risk_level']},oid={inherited_oid}"
            )
            trace.append(f"intent:{intent}({','.join(sub_intents)})")

            return {
                "order_id": inherited_oid,
                "intent": intent,
                "sub_intents": sub_intents,
                "recent_history": sess_ctx["recent_turns"],
                "user_profile": profile,
                "react_steps": [],
                "used_tool_call_mode": "deterministic_react",
                "self_healed_count": 0,
                "done": False,
                "trace_steps": trace,
            }

        def reason_cot_node(state: ReActAgentState) -> dict[str, Any]:
            steps = list(state.get("react_steps") or [])
            msg = state["message"]
            sub_intents = state.get("sub_intents") or ["urge_delivery"]
            snap = state.get("order_snapshot")

            if steps and steps[-1].get("harness_status") == "CIRCUIT_BREAK":
                return {"pending_thought": "触发最大步数熔断，立即收敛回复。", "pending_action": None, "done": True}

            # 1. 优先尝试原生 Function Calling / CoT LLM 步进
            llm_out = self._llm_react_step(state)
            if llm_out is not None:
                th, act, fin, mode = llm_out
                if act is not None:
                    return {
                        "pending_thought": th,
                        "pending_action": act,
                        "used_tool_call_mode": mode,
                        "done": False,
                    }
                if fin is not None:
                    return {
                        "pending_thought": th,
                        "pending_action": None,
                        "final_reply": fin,
                        "used_tool_call_mode": mode,
                        "done": True,
                    }

            # 2. 离线确定性多步 CoT ReAct 规划器（零外部 API 依赖且 100% 复现多步工具链与 Self-Heal）
            def _make_act(tool: str, args: dict[str, Any]) -> dict[str, Any]:
                return {"tool": tool, "args": args, "tool_call_id": f"det_{len(steps)+1}_{tool}"}

            if state.get("guardrail_blocked_reason") and state.get("escalation_result") is None:
                risk_code = state["guardrail_blocked_reason"]
                last_obs = steps[-1]["observation"] if steps else {}
                return {
                    "pending_thought": f"Harness 前置护栏已阻断高危写操作（{risk_code}），按安全红线立即调用 escalate_to_human 生成专席工单。",
                    "pending_action": _make_act(
                        "escalate_to_human",
                        {
                            "category": "CLM",
                            "reason": last_obs.get("reason", f"触发风控拦截 {risk_code}"),
                            "order_id": snap["order_id"] if snap and snap.get("found") else state.get("order_id"),
                        },
                    ),
                    "done": False,
                }

            if steps and steps[-1].get("harness_status") == "SELF_HEAL_RETRY":
                oid = snap["order_id"] if snap and snap.get("found") else (state.get("order_id") or "ORD-UNKNOWN")
                full_loss = any(k in msg for k in ("全洒", "压扁", "漏送", "少送", "没收到"))
                fixed_ratio = 1.0 if full_loss else 0.5
                return {
                    "pending_thought": (
                        f"Observation 显示上一步 approve_damage_claim 参数未通过 Pydantic Schema 校验，"
                        f"按提示修正为合法值 loss_ratio={fixed_ratio} 并补全 reason 字段进行 Self-Heal 重试。"
                    ),
                    "pending_action": _make_act(
                        "approve_damage_claim",
                        {
                            "order_id": oid,
                            "loss_ratio": fixed_ratio,
                            "reason": "餐品破损/洒漏常规餐损自动理赔",
                        },
                    ),
                    "done": False,
                }

            if "human_handoff" in sub_intents:
                if snap is None:
                    return {
                        "pending_thought": "用户明确要求转人工，先调用 get_order_status 拉取关联订单上下文以便同步坐席。",
                        "pending_action": _make_act(
                            "get_order_status",
                            {"user_id": state["user_id"], "order_id": state.get("order_id")},
                        ),
                        "done": False,
                    }
                if state.get("escalation_result") is None:
                    return {
                        "pending_thought": "已获取订单上下文，调用 escalate_to_human 接入人工优先队列。",
                        "pending_action": _make_act(
                            "escalate_to_human",
                            {
                                "category": "CS",
                                "reason": "用户显式要求人工客服介入",
                                "order_id": snap["order_id"] if snap.get("found") else state.get("order_id"),
                            },
                        ),
                        "done": False,
                    }
                return {"pending_thought": "人工工单已生成，输出最终回复。", "pending_action": None, "done": True}

            if sub_intents == ["meal_recommend"]:
                if state.get("recommend_result") is None:
                    return {
                        "pending_thought": "用户咨询餐品推荐，调用 recommend_meals 查询午市限量秒杀与高分门店。",
                        "pending_action": _make_act("recommend_meals", {"preference": msg[:40]}),
                        "done": False,
                    }
                return {"pending_thought": "已获取推荐列表，生成答复。", "pending_action": None, "done": True}

            if self.harness.detect_prompt_injection(msg) and snap is not None and snap.get("found"):
                if state.get("claim_result") is None and state.get("guardrail_blocked_reason") is None:
                    return {
                        "pending_thought": "用户请求大额/异常赔付，提交 approve_damage_claim 交由 Harness 安全护栏校验。",
                        "pending_action": _make_act(
                            "approve_damage_claim",
                            {"order_id": snap["order_id"], "loss_ratio": 1.0, "reason": "用户索赔请求"},
                        ),
                        "done": False,
                    }

            if snap is None:
                return {
                    "pending_thought": "处理具体售后诉求前，先调用 get_order_status 查询订单状态、耗时、金额与骑手绑定情况。",
                    "pending_action": _make_act(
                        "get_order_status",
                        {"user_id": state["user_id"], "order_id": state.get("order_id")},
                    ),
                    "done": False,
                }

            if not snap.get("found"):
                return {"pending_thought": "未检索到关联订单，引导用户补充订单号。", "pending_action": None, "done": True}

            oid = snap["order_id"]

            if "urge_delivery" in sub_intents:
                if snap.get("rider_id") and state.get("rider_distance_km") is None and not any(
                    s.get("action", {}).get("tool") == "get_rider_distance" for s in steps
                ):
                    return {
                        "pending_thought": f"订单 `{oid}` 已指派骑手 #{snap['rider_id']}，调用 get_rider_distance 获取实时公里数与剩余 ETA。",
                        "pending_action": _make_act(
                            "get_rider_distance",
                            {
                                "rider_id": int(snap["rider_id"]),
                                "user_longitude": float(snap["user_longitude"]),
                                "user_latitude": float(snap["user_latitude"]),
                            },
                        ),
                        "done": False,
                    }
                if int(snap.get("overdue_minutes", 0)) >= 15 and state.get("voucher_result") is None:
                    return {
                        "pending_thought": f"核实订单 `{oid}` 已超时 {snap['overdue_minutes']} 分钟（>=15分钟），调用 issue_timeout_voucher 自动发放 5 元超时券。",
                        "pending_action": _make_act(
                            "issue_timeout_voucher",
                            {"order_id": oid, "overdue_minutes": int(snap["overdue_minutes"])},
                        ),
                        "done": False,
                    }

            if "damage_claim" in sub_intents and state.get("claim_result") is None and state.get("escalation_result") is None:
                if state.get("inject_malformed_once") and not state.get("malformed_injected"):
                    return {
                        "pending_thought": f"订单 `{oid}` 申请餐损理赔，尝试调用 approve_damage_claim 办理赔付。",
                        "pending_action": _make_act(
                            "approve_damage_claim",
                            {"order_id": oid, "loss_ratio": 1.8},
                        ),
                        "malformed_injected": True,
                        "done": False,
                    }
                full_loss = any(k in msg for k in ("全洒", "压扁", "漏送", "少送", "没收到"))
                ratio = 1.0 if full_loss else 0.5
                return {
                    "pending_thought": (
                        f"订单 `{oid}` 涉及餐损诉求（金额 ¥{snap['total_cents']/100:.2f}），"
                        f"通过 Harness 校验食安/大额/高频红线后执行 approve_damage_claim(loss_ratio={ratio})。"
                    ),
                    "pending_action": _make_act(
                        "approve_damage_claim",
                        {"order_id": oid, "loss_ratio": ratio, "reason": "餐品洒漏/破损餐损理赔"},
                    ),
                    "done": False,
                }

            if "cancel_refund" in sub_intents:
                if state.get("cancel_result") is None:
                    return {
                        "pending_thought": f"用户申请取消订单 `{oid}`，调用 cancel_order 核查状态并执行未付关单或未派单退款。",
                        "pending_action": _make_act(
                            "cancel_order",
                            {"order_id": oid, "user_id": snap["user_id"]},
                        ),
                        "done": False,
                    }
                if not state["cancel_result"].get("cancelled") and state.get("escalation_result") is None:
                    return {
                        "pending_thought": f"cancel_order 返回订单处于 `{snap['status']}` 不可自动拦截，调用 escalate_to_human 转人工协商。",
                        "pending_action": _make_act(
                            "escalate_to_human",
                            {
                                "category": "REF",
                                "reason": f"订单处于 {snap['status']} 状态申请退单，需人工联系商家与骑手协商",
                                "order_id": oid,
                            },
                        ),
                        "done": False,
                    }

            return {
                "pending_thought": "所有必要工具均已执行完毕，汇总全部 Observation 生成最终答复。",
                "pending_action": None,
                "done": True,
            }

        def act_with_harness_node(state: ReActAgentState) -> dict[str, Any]:
            act = state["pending_action"]
            assert act is not None
            tool_name = str(act["tool"])
            tool_args = dict(act.get("args") or {})
            call_id = str(act.get("tool_call_id") or f"call_{uuid.uuid4().hex[:8]}")

            ctx = HarnessContext(
                turn_id=state["turn_id"],
                user_id=state["user_id"],
                user_message=state["message"],
                order_snapshot=state.get("order_snapshot"),
                user_profile=state.get("user_profile"),
            )
            res = self.harness.run_tool(tool_name, tool_args, ctx)

            steps = list(state.get("react_steps") or [])
            steps.append(
                {
                    "step": len(steps) + 1,
                    "thought": state.get("pending_thought", ""),
                    "action": {"tool": tool_name, "args": tool_args, "tool_call_id": call_id},
                    "harness_status": res.status,
                    "observation": res.observation,
                }
            )
            trace = list(state.get("trace_steps") or [])
            trace.append(f"step{len(steps)}:{tool_name}->{res.status}")

            updates: dict[str, Any] = {
                "react_steps": steps,
                "pending_action": None,
                "trace_steps": trace,
            }

            if res.status == "GUARDRAIL_BLOCKED":
                updates["guardrail_blocked_reason"] = res.blocked_reason
                return updates

            if res.status == "SELF_HEAL_RETRY":
                return updates

            if res.status == "OK":
                if len(steps) >= 2 and steps[-2].get("harness_status") == "SELF_HEAL_RETRY":
                    updates["self_healed_count"] = int(state.get("self_healed_count", 0)) + 1

                obs = res.observation
                if tool_name == "get_order_status":
                    updates["order_snapshot"] = obs
                    if obs.get("found"):
                        updates["order_id"] = obs["order_id"]
                        updates["overdue_minutes"] = int(obs.get("overdue_minutes", 0))
                elif tool_name == "get_rider_distance":
                    if obs.get("found"):
                        updates["rider_distance_km"] = obs["distance_km"]
                        updates["eta_remaining_min"] = obs["eta_remaining_minutes"]
                elif tool_name == "issue_timeout_voucher":
                    updates["voucher_result"] = obs
                elif tool_name == "approve_damage_claim":
                    updates["claim_result"] = obs
                elif tool_name == "cancel_order":
                    updates["cancel_result"] = obs
                elif tool_name == "recommend_meals":
                    updates["recommend_result"] = obs
                elif tool_name == "escalate_to_human":
                    updates["escalation_result"] = obs

            return updates

        def route_after_reason(state: ReActAgentState) -> Literal["act", "finalize"]:
            if not state.get("done") and state.get("pending_action") is not None:
                return "act"
            return "finalize"

        def persist_and_finalize_node(state: ReActAgentState) -> dict[str, Any]:
            reply, action_taken, comp_cents, auto_resolved, escalated = self._compose_final_reply(state)
            if state.get("final_reply") and not state.get("guardrail_blocked_reason"):
                reply = state["final_reply"]
            elif self.enable_llm_polish:
                llm = self._get_llm()
                if llm is not None:
                    try:
                        resp = llm.invoke(
                            [
                                SystemMessage(
                                    content="你是 SwiftEats 外卖智能客服。请在严格保留所有订单号、金额、距离、工单号与结论不变的前提下，润色以下中文客服回复，禁止编造额外赔付承诺。"
                                ),
                                HumanMessage(content=f"用户原话：{state['message']}\n\n系统草稿：\n{reply}"),
                            ]
                        )
                        reply = str(resp.content).strip() or reply
                    except Exception:
                        pass

            steps = state.get("react_steps") or []
            trajectory = [s["action"]["tool"] for s in steps if s.get("action")]
            esc_res = state.get("escalation_result")
            reasoning_summary = " -> ".join(
                f"S{s['step']}:{s['action']['tool']}({s['harness_status']})"
                for s in steps
                if s.get("action")
            ) or "direct_reply"

            # Structured Outputs 强契约构造与 Pydantic 校验（决策字段不可被大模型幻觉篡改）
            structured = StructuredAgentDecision(
                intent=state["intent"],
                action_taken=action_taken,
                auto_resolved=auto_resolved,
                escalated_to_human=escalated,
                compensation_cents=comp_cents,
                escalation_ticket_id=esc_res["ticket_id"] if esc_res else None,
                guardrail_triggered=state.get("guardrail_blocked_reason"),
                tool_trajectory=trajectory,
                reasoning_summary=reasoning_summary,
                reply=reply,
            )

            oid = (
                state["order_snapshot"]["order_id"]
                if state.get("order_snapshot") and state["order_snapshot"].get("found")
                else state.get("order_id")
            )
            self.memory.save_checkpoint(
                session_id=state["session_id"],
                user_id=state["user_id"],
                order_id=oid,
                intent=state["intent"],
                user_message=state["message"],
                react_steps=steps,
                final_reply=reply,
                auto_resolved=auto_resolved,
                escalated=escalated,
                compensation_cents=comp_cents,
            )

            if state.get("claim_result") and state["claim_result"].get("approved"):
                self.memory.record_user_claim(
                    user_id=state["user_id"],
                    order_id=oid,
                    compensation_cents=int(state["claim_result"]["compensation_cents"]),
                    count_as_damage_claim=True,
                )

            return {
                "order_id": oid,
                "action_taken": action_taken,
                "compensation_cents": comp_cents,
                "auto_resolved": auto_resolved,
                "escalated_to_human": escalated,
                "final_reply": reply,
                "structured_decision": structured.model_dump(),
            }

        builder = StateGraph(ReActAgentState)
        builder.add_node("load_memory", load_memory_node)
        builder.add_node("reason_cot", reason_cot_node)
        builder.add_node("act_with_harness", act_with_harness_node)
        builder.add_node("persist_and_finalize", persist_and_finalize_node)

        builder.add_edge(START, "load_memory")
        builder.add_edge("load_memory", "reason_cot")
        builder.add_conditional_edges(
            "reason_cot",
            route_after_reason,
            {"act": "act_with_harness", "finalize": "persist_and_finalize"},
        )
        builder.add_edge("act_with_harness", "reason_cot")
        builder.add_edge("persist_and_finalize", END)
        return builder.compile()

    def handle_request(
        self,
        *,
        user_id: str,
        message: str,
        order_id: str | None = None,
        session_id: str | None = None,
        inject_malformed_once: bool = False,
    ) -> AgentServiceResult:
        sid = session_id or f"sess_{user_id}"
        turn_id = f"{sid}:{uuid.uuid4().hex[:8]}"
        self.harness.begin_turn(turn_id)
        try:
            state = self.graph.invoke(
                {
                    "turn_id": turn_id,
                    "session_id": sid,
                    "user_id": user_id,
                    "order_id": order_id,
                    "message": message,
                    "inject_malformed_once": inject_malformed_once,
                    "malformed_injected": False,
                    "trace_steps": [],
                },
                config={"recursion_limit": 25},
            )
        finally:
            self.harness.end_turn(turn_id)

        auto_resolved = bool(state.get("auto_resolved", False))
        escalated = bool(state.get("escalated_to_human", False))
        comp = int(state.get("compensation_cents", 0))
        react_steps = state.get("react_steps") or []
        esc_res = state.get("escalation_result")
        raw_sd = state.get("structured_decision")
        sd = StructuredAgentDecision(**raw_sd) if raw_sd else None

        with self._metrics_lock:
            self.metrics.total_tickets += 1
            if auto_resolved:
                self.metrics.auto_resolved_tickets += 1
            if escalated:
                self.metrics.escalated_tickets += 1
            self.metrics.total_compensation_cents += comp
            self.metrics.total_react_steps += len(react_steps)

        return AgentServiceResult(
            intent=state["intent"],
            session_id=sid,
            order_id=state.get("order_id"),
            auto_resolved=auto_resolved,
            escalated_to_human=escalated,
            action_taken=state.get("action_taken", ""),
            compensation_cents=comp,
            escalation_ticket_id=esc_res["ticket_id"] if esc_res else None,
            rider_distance_km=state.get("rider_distance_km"),
            overdue_minutes=int(state.get("overdue_minutes", 0)),
            reply=state.get("final_reply", ""),
            tool_call_mode=state.get("used_tool_call_mode", "deterministic_react"),
            react_steps=react_steps,
            self_healed_count=int(state.get("self_healed_count", 0)),
            guardrail_triggered=state.get("guardrail_blocked_reason"),
            memory_risk_level=(state.get("user_profile") or {}).get("risk_level", "NORMAL"),
            structured_decision=sd,
            trace_steps=state.get("trace_steps") or [],
        )