import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HIGH_FREQ_CLAIM_THRESHOLD = 3  # 近 7 天累计自动理赔 >= 3 次触发高频风控画像


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteAgentMemory:
    """
    基于 SQLite 的 Agent 持久化记忆与 Checkpointer 存储：
    - agent_checkpoints: 保存每轮 ReAct 思维链轨迹、工具 Observation 与多轮会话上下文；
    - user_service_profiles: 保存跨会话用户理赔频次与风控画像，支撑异常高频索赔拦截。
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    order_id TEXT,
                    turn_index INTEGER NOT NULL,
                    intent TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    react_trace_json TEXT NOT NULL,
                    final_reply TEXT NOT NULL,
                    auto_resolved INTEGER NOT NULL,
                    escalated INTEGER NOT NULL,
                    compensation_cents INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ckpt_session ON agent_checkpoints(session_id, turn_index);

                CREATE TABLE IF NOT EXISTS user_service_profiles (
                    user_id TEXT PRIMARY KEY,
                    total_claims INTEGER NOT NULL DEFAULT 0,
                    claim_timestamps_json TEXT NOT NULL DEFAULT '[]',
                    total_comp_cents INTEGER NOT NULL DEFAULT 0,
                    last_order_id TEXT,
                    risk_level TEXT NOT NULL DEFAULT 'NORMAL',
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def load_session_context(self, session_id: str, *, limit: int = 5) -> dict[str, Any]:
        """读取同一 session_id 最近若干轮历史与最后绑定的 order_id，用于多轮追问继承。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT turn_index, order_id, intent, user_message, final_reply, react_trace_json, created_at
                FROM agent_checkpoints
                WHERE session_id = ?
                ORDER BY turn_index DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()

        if not rows:
            return {"turn_count": 0, "last_order_id": None, "recent_turns": []}

        rows_asc = list(reversed(rows))
        last_order_id = next((r["order_id"] for r in rows if r["order_id"]), None)
        return {
            "turn_count": int(rows[0]["turn_index"]),
            "last_order_id": last_order_id,
            "recent_turns": [
                {
                    "turn_index": int(r["turn_index"]),
                    "order_id": r["order_id"],
                    "intent": r["intent"],
                    "user_message": r["user_message"],
                    "final_reply": r["final_reply"],
                    "react_steps": json.loads(r["react_trace_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows_asc
            ],
        }

    def save_checkpoint(
        self,
        *,
        session_id: str,
        user_id: str,
        order_id: str | None,
        intent: str,
        user_message: str,
        react_steps: list[dict[str, Any]],
        final_reply: str,
        auto_resolved: bool,
        escalated: bool,
        compensation_cents: int,
    ) -> int:
        """持久化本轮完整 ReAct 检查点轨迹并返回 turn_index。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) AS max_turn FROM agent_checkpoints WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_turn = int(row["max_turn"]) + 1
            self._conn.execute(
                """
                INSERT INTO agent_checkpoints (
                    session_id, user_id, order_id, turn_index, intent,
                    user_message, react_trace_json, final_reply,
                    auto_resolved, escalated, compensation_cents, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_id,
                    order_id,
                    next_turn,
                    intent,
                    user_message,
                    json.dumps(react_steps, ensure_ascii=False),
                    final_reply,
                    1 if auto_resolved else 0,
                    1 if escalated else 0,
                    compensation_cents,
                    _utcnow_iso(),
                ),
            )
            self._conn.commit()
            return next_turn

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """读取跨会话用户售后画像，并动态统计近 7 天理赔频次。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM user_service_profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()

        if row is None:
            return {
                "user_id": user_id,
                "total_claims": 0,
                "recent_7d_claims": 0,
                "total_comp_cents": 0,
                "last_order_id": None,
                "risk_level": "NORMAL",
            }

        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        ts_list: list[str] = json.loads(row["claim_timestamps_json"] or "[]")
        recent_7d = 0
        for ts in ts_list:
            try:
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt >= cutoff:
                    recent_7d += 1
            except ValueError:
                continue

        risk_level = "HIGH_FREQ_RISK" if recent_7d >= HIGH_FREQ_CLAIM_THRESHOLD else "NORMAL"
        return {
            "user_id": user_id,
            "total_claims": int(row["total_claims"]),
            "recent_7d_claims": recent_7d,
            "total_comp_cents": int(row["total_comp_cents"]),
            "last_order_id": row["last_order_id"],
            "risk_level": risk_level,
        }

    def record_user_claim(
        self,
        *,
        user_id: str,
        order_id: str | None,
        compensation_cents: int,
        count_as_damage_claim: bool = True,
    ) -> dict[str, Any]:
        """更新跨会话用户售后理赔记录；餐损理赔计入近 7 天风控频次。"""
        now_iso = _utcnow_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM user_service_profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                ts_list = [now_iso] if count_as_damage_claim else []
                total_claims = 1 if count_as_damage_claim else 0
                total_comp = compensation_cents
            else:
                ts_list = json.loads(row["claim_timestamps_json"] or "[]")
                total_claims = int(row["total_claims"])
                total_comp = int(row["total_comp_cents"]) + compensation_cents
                if count_as_damage_claim:
                    ts_list.append(now_iso)
                    total_claims += 1

            risk_level = (
                "HIGH_FREQ_RISK" if len(ts_list) >= HIGH_FREQ_CLAIM_THRESHOLD else "NORMAL"
            )
            self._conn.execute(
                """
                INSERT INTO user_service_profiles (
                    user_id, total_claims, claim_timestamps_json,
                    total_comp_cents, last_order_id, risk_level, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    total_claims = excluded.total_claims,
                    claim_timestamps_json = excluded.claim_timestamps_json,
                    total_comp_cents = excluded.total_comp_cents,
                    last_order_id = COALESCE(excluded.last_order_id, user_service_profiles.last_order_id),
                    risk_level = excluded.risk_level,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    total_claims,
                    json.dumps(ts_list[-20:], ensure_ascii=False),
                    total_comp,
                    order_id,
                    risk_level,
                    now_iso,
                ),
            )
            self._conn.commit()
        return self.get_user_profile(user_id)

    def get_session_trace(self, session_id: str) -> list[dict[str, Any]]:
        """导出某会话的全部 ReAct 推理轨迹（用于人工接管回放与可观测审计）。"""
        return self.load_session_context(session_id, limit=50)["recent_turns"]

    def stats(self) -> dict[str, int]:
        with self._lock:
            ckpt_cnt = int(
                self._conn.execute("SELECT COUNT(*) FROM agent_checkpoints").fetchone()[0]
            )
            profile_cnt = int(
                self._conn.execute("SELECT COUNT(*) FROM user_service_profiles").fetchone()[0]
            )
            high_risk_cnt = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM user_service_profiles WHERE risk_level = 'HIGH_FREQ_RISK'"
                ).fetchone()[0]
            )
        return {
            "persisted_checkpoints": ckpt_cnt,
            "tracked_user_profiles": profile_cnt,
            "high_freq_risk_users": high_risk_cnt,
        }