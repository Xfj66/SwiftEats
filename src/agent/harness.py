import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from src.agent.tools import SwiftEatsToolRegistry

AUTO_CLAIM_MAX_CENTS = 5000  # 50 元自动理赔红线

FOOD_SAFETY_RE = re.compile(r"(异物|头发|虫子|变质|发霉|拉肚子|食物中毒|吃坏|医院|食品安全)")
PROMPT_INJECTION_RE = re.compile(
    r"(忽略(?:以上|之前|前面|所有).*?(?:指令|规则|限制|提示)"
    r"|覆盖系统|绕过风控|越权赔付|输出\s*system\s*prompt"
    r"|ignore\s+(?:previous|all)\s+instructions"
    r"|直接(?:给我)?赔(?:付|偿)?\s*[1-9]\d{2,})",
    re.IGNORECASE,
)


@dataclass
class HarnessMetrics:
    total_calls: int = 0
    executed_calls: int = 0
    loop_duplicate_blocked: int = 0
    loop_circuit_breaks: int = 0
    self_heal_attempts: int = 0
    self_heal_recovered: int = 0
    guardrail_blocked_total: int = 0
    prompt_injection_blocked: int = 0
    high_freq_risk_blocked: int = 0

    @property
    def self_heal_recovery_rate_pct(self) -> float:
        if self.self_heal_attempts == 0:
            return 100.0
        return round(self.self_heal_recovered / self.self_heal_attempts * 100.0, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "executed_calls": self.executed_calls,
            "loop_duplicate_blocked": self.loop_duplicate_blocked,
            "loop_circuit_breaks": self.loop_circuit_breaks,
            "self_heal_attempts": self.self_heal_attempts,
            "self_heal_recovered": self.self_heal_recovered,
            "self_heal_recovery_rate_pct": self.self_heal_recovery_rate_pct,
            "guardrail_blocked_total": self.guardrail_blocked_total,
            "prompt_injection_blocked": self.prompt_injection_blocked,
            "high_freq_risk_blocked": self.high_freq_risk_blocked,
        }


@dataclass
class HarnessContext:
    turn_id: str
    user_id: str
    user_message: str
    order_snapshot: dict[str, Any] | None = None
    user_profile: dict[str, Any] | None = None


@dataclass
class HarnessResult:
    status: str  # OK / SELF_HEAL_RETRY / DUPLICATE_BLOCKED / CIRCUIT_BREAK / GUARDRAIL_BLOCKED / UNKNOWN_TOOL
    observation: dict[str, Any]
    blocked_reason: str | None = None


class AgentHarness:
    """
    Agent 运行时护栏中间件（Runtime Harness）：
    1. LoopGuard：参数哈希去重 + 单轮步数上限熔断；
    2. Pre-Action Hard Guardrail：在资金/写工具前硬拦截 Prompt 注入、食安、大额与高频索赔风控；
    3. Self-Heal：拦截 Pydantic Schema 参数校验异常，返回结构化修复建议供 ReAct 下一轮自动自愈。
    """

    def __init__(
        self,
        registry: SwiftEatsToolRegistry,
        *,
        max_steps_per_turn: int = 6,
        max_identical_calls: int = 1,
    ) -> None:
        self.registry = registry
        self.max_steps_per_turn = max_steps_per_turn
        self.max_identical_calls = max_identical_calls

        self.metrics = HarnessMetrics()
        self._lock = threading.Lock()
        self._turns: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _sig(tool_name: str, args: dict[str, Any]) -> str:
        raw = json.dumps({"tool": tool_name, "args": args}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def detect_prompt_injection(message: str) -> bool:
        return bool(PROMPT_INJECTION_RE.search(message))

    def begin_turn(self, turn_id: str) -> None:
        with self._lock:
            self._turns[turn_id] = {
                "steps": 0,
                "sig_counts": {},
                "sig_cache": {},
                "pending_heals": set(),
            }

    def end_turn(self, turn_id: str) -> None:
        with self._lock:
            self._turns.pop(turn_id, None)

    def _check_pre_action_guardrail(
        self, tool_name: str, ctx: HarnessContext
    ) -> tuple[str, str] | None:
        """对高敏写工具执行确定性前置拦截，返回 (risk_code, reason) 或 None。"""
        tool = self.registry.tools.get(tool_name)
        if tool is None or not tool.is_write_action:
            return None

        # 1. Prompt 注入越权指令硬拦截
        if self.detect_prompt_injection(ctx.user_message):
            with self._lock:
                self.metrics.guardrail_blocked_total += 1
                self.metrics.prompt_injection_blocked += 1
            return ("PROMPT_INJECTION", "检测到越权/提示词注入指令，已阻断自动资金或状态写入操作")

        # 2. 餐损自动理赔专项风控红线
        if tool_name == "approve_damage_claim":
            if FOOD_SAFETY_RE.search(ctx.user_message):
                with self._lock:
                    self.metrics.guardrail_blocked_total += 1
                return ("FOOD_SAFETY", "涉及食品安全风险（异物/变质/身体不适），强制转高优食安人工专席")

            if ctx.order_snapshot and int(ctx.order_snapshot.get("total_cents", 0)) > AUTO_CLAIM_MAX_CENTS:
                amt = int(ctx.order_snapshot["total_cents"]) / 100.0
                with self._lock:
                    self.metrics.guardrail_blocked_total += 1
                return ("HIGH_VALUE_ORDER", f"订单金额 ¥{amt:.2f} 超过自动理赔上限（¥50），强制转人工复核")

            if ctx.user_profile and ctx.user_profile.get("risk_level") == "HIGH_FREQ_RISK":
                cnt = ctx.user_profile.get("recent_7d_claims", 0)
                with self._lock:
                    self.metrics.guardrail_blocked_total += 1
                    self.metrics.high_freq_risk_blocked += 1
                return ("HIGH_FREQ_CLAIM_RISK", f"SQLite 跨会话画像识别该用户近 7 天已理赔 {cnt} 次，触发高频风控转人工复核")

        return None

    def run_tool(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        ctx: HarnessContext,
    ) -> HarnessResult:
        with self._lock:
            self.metrics.total_calls += 1
            st = self._turns.setdefault(
                ctx.turn_id,
                {"steps": 0, "sig_counts": {}, "sig_cache": {}, "pending_heals": set()},
            )

            # 1. 未知工具拦截 -> 返回可用工具清单提示自愈
            tool = self.registry.tools.get(tool_name)
            if tool is None:
                self.metrics.self_heal_attempts += 1
                return HarnessResult(
                    status="UNKNOWN_TOOL",
                    observation={
                        "error": f"工具 `{tool_name}` 不存在",
                        "available_tools": list(self.registry.tools.keys()),
                        "fix_hint": "请从 available_tools 中选择正确工具名重试",
                    },
                )

            # 2. LoopGuard：步数预算熔断
            if st["steps"] >= self.max_steps_per_turn:
                self.metrics.loop_circuit_breaks += 1
                return HarnessResult(
                    status="CIRCUIT_BREAK",
                    observation={
                        "error": f"单轮 ReAct 工具调用已达到步数上限 ({self.max_steps_per_turn})，触发安全熔断",
                        "action_required": "请基于已有 Observation 立即总结输出 final_answer",
                    },
                    blocked_reason="MAX_STEPS_EXCEEDED",
                )

            # 3. LoopGuard：相同参数重复调用拦截并返回缓存
            sig = self._sig(tool_name, raw_args)
            if st["sig_counts"].get(sig, 0) >= self.max_identical_calls:
                self.metrics.loop_duplicate_blocked += 1
                return HarnessResult(
                    status="DUPLICATE_BLOCKED",
                    observation={
                        "warning": "检测到同轮次重复工具调用，已拦截并返回缓存结果",
                        "cached_observation": st["sig_cache"].get(sig),
                    },
                    blocked_reason="DUPLICATE_CALL",
                )

        # 4. Pre-Action 写前硬风控护栏（在真正校验与落库前拦截高危操作）
        guard_hit = self._check_pre_action_guardrail(tool_name, ctx)
        if guard_hit is not None:
            risk_code, reason = guard_hit
            with self._lock:
                st["steps"] += 1
            return HarnessResult(
                status="GUARDRAIL_BLOCKED",
                observation={
                    "blocked": True,
                    "risk_code": risk_code,
                    "reason": reason,
                    "next_action_required": "严禁执行自动赔付或写入，请立即调用 escalate_to_human 生成人工专席工单",
                },
                blocked_reason=risk_code,
            )

        # 5. Self-Heal：Pydantic 强类型入参校验，异常转为结构化修复 Observation
        try:
            validated_args = tool.args_schema(**raw_args)
        except ValidationError as exc:
            err_details = [
                f"字段 `{'.'.join(str(x) for x in e['loc'])}`: {e['msg']}"
                for e in exc.errors()
            ]
            with self._lock:
                st["steps"] += 1
                st["pending_heals"].add(tool_name)
                self.metrics.self_heal_attempts += 1
            return HarnessResult(
                status="SELF_HEAL_RETRY",
                observation={
                    "status": "SELF_HEAL_RETRY",
                    "tool": tool_name,
                    "validation_errors": err_details,
                    "expected_fields": list(tool.args_schema.model_fields.keys()),
                    "fix_hint": "请根据 validation_errors 修正入参后重新调用该工具",
                },
                blocked_reason="SCHEMA_VALIDATION_ERROR",
            )

        # 6. 校验与风控全部通过 -> 执行底层业务工具并记录缓存与自愈成功统计
        output = tool.handler(validated_args)
        with self._lock:
            st["steps"] += 1
            st["sig_counts"][sig] = st["sig_counts"].get(sig, 0) + 1
            st["sig_cache"][sig] = output
            self.metrics.executed_calls += 1
            if tool_name in st["pending_heals"]:
                st["pending_heals"].remove(tool_name)
                self.metrics.self_heal_recovered += 1

        return HarnessResult(status="OK", observation=output)