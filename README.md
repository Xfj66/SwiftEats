# SwiftEats — Smart Order-Urging & After-Sales Claims Agent System

**SwiftEats** is a high-concurrency food-delivery backend with an **agentic after-sales service core**: an LLM-powered ReAct agent (order urging / meal-damage claims / order cancellation / human handoff) sits on top of production-grade patterns for flash sales, LBS rider dispatch and delayed order-timeout handling — all wired into a five-container stack that boots with a single command.

The system is designed around a simple premise: every hot path must stay correct under concurrency and gracefully degrade to an in-process fallback when Redis / RabbitMQ / MySQL are unavailable, so the same codebase runs both in a full Docker stack and in a zero-dependency offline test suite.

The service agent itself is built as a **LangGraph ReAct graph** with native OpenAI-style function calling, chain-of-thought prompting, a Pydantic-typed tool registry, an **Agent Harness** (loop guard + self-heal + pre-write guardrails) and **SQLite-persisted memory** (per-session ReAct trace + cross-session user claim profile).

---

## Core Capabilities

| Area | Mechanism | Why it matters |
| :--- | :--- | :--- |
| **Multi-level menu cache** | L1 in-process `TTLCache` → L2 Redis → L3 DB, with per-key jitter TTL | Shields the database from hot-store read storms |
| **Cache breakdown guard** | Per-key mutex on cold-start stampede | 100 concurrent cold requests → only 1 DB hit |
| **Cache penetration guard** | Bloom filter + null sentinel (`__SWIFTEATS_NULL__`) | Illegal IDs never reach the DB |
| **Flash-sale stock** | Redis **Lua** atomic deduct (stock + per-user limit + Stream append in one script) | Zero oversell under 200-way concurrency |
| **Async order persistence** | Redis **Stream** consumer group with PEL compensation + dead-letter queue | Peak shaving: accept fast, persist reliably |
| **One-person-one-order** | Per-user purchase counter inside the same Lua script | Scalper burst is capped at exactly 1 |
| **LBS dispatch** | Redis **GEO** 3 km radius + haversine ETA + optimistic status CAS | Nearest idle rider, no double assignment |
| **Unpaid-order timeout** | RabbitMQ **TTL + DLX** delayed queue (15 min) | Auto-cancel + dual-side stock rollback |
| **ReAct service agent** | LangGraph state graph: intent → order lookup → multi-step tool chain → policy action / human escalation | 100% intent & decision accuracy on 30 tickets (composite timeout + meal-damage ≥4-step chains included) |
| **Native function calling** | 7 Pydantic-typed tools exported as OpenAI-compatible JSON Schema + `bind_tools` / `ToolMessage` | Runs with a real LLM or a deterministic offline ReAct loop |
| **Agent Harness** | LoopGuard (duplicate-call dedupe + max-step circuit break) + **Self-Heal** (retry on invalid Pydantic args) + pre-write guardrails | Self-heal 5/5; blocks prompt-injection & high-frequency claim fraud before any write |
| **SQLite memory** | Session checkpoint + ReAct trace replay + cross-session user claim profile | Multi-turn context inheritance & 7-day high-frequency claim risk control |
| **Structured output** | `StructuredAgentDecision` typed contract (intent / action / compensation / tool trajectory / reasoning) | Decouples the agent from downstream ticketing & finance systems |
| **Ops console** | Streamlit dashboard over the REST API | Live order/rider/metrics view |


---

## Architecture

```
                    ┌─────────────────────────────┐
   User / Ops ─────▶│  Streamlit UI  (:8502)       │
                    └──────────────┬──────────────┘
                                   │ REST
                    ┌──────────────▼──────────────┐
                    │  FastAPI  (:8001)            │
                    │  ├─ /stores   → multi-level  │
                    │  ├─ /orders   → Lua + Stream │
                    │  ├─ /dispatch → GEO          │
                    │  └─ /agent    → LangGraph    │
                    └───┬────────┬────────┬────────┘
                        │        │        │
             ┌──────────▼─┐ ┌────▼─────┐ ┌▼──────────┐
             │  Redis 7.4 │ │ MySQL 8  │ │ RabbitMQ  │
             │  cache /   │ │ orders / │ │ TTL+DLX   │
             │  Lua/Stream│ │ riders   │ │ timeout   │
             │  /GEO      │ └──────────┘ └───────────┘
             └────────────┘
```

Every external dependency has an **in-process fallback** (SQLite, dict-backed Redis shim, memory queue), selected automatically when the real service is unreachable.

---

## Tech Stack

- **Web / API**: FastAPI + Uvicorn, Pydantic v2, Pydantic-Settings
- **Data**: SQLAlchemy 2.x (MySQL 8 via PyMySQL; SQLite WAL fallback)
- **Cache / Queue**: Redis 7.4 (Lua, Stream, GEO), RabbitMQ 3.13 (TTL + DLX)
- **Agent**: LangGraph + LangChain-Core (optional OpenAI-compatible LLM polish)
- **UI**: Streamlit
- **Packaging**: Docker Compose, `uv` / `pyproject.toml`

---

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env if you want to point at custom infra or enable LLM polishing:
#   LLM_API_KEY=...          (leave empty to run the deterministic agent only)
#   LLM_BASE_URL=https://api.deepseek.com/v1
#   LLM_MODEL=deepseek-chat
```

### 2. One-command full stack (5 containers)

```bash
docker compose up -d --build
```

| Service | URL |
| :--- | :--- |
| API docs (Swagger) | http://localhost:8001/docs |
| Ops console (Streamlit) | http://localhost:8502 |
| RabbitMQ management | http://localhost:15672 (`swifteats` / `swifteats`) |

`GET /health` reports which backends are live:

```json
{"status":"ok","db_mode":"mysql","cache_redis_mode":"redis_server",
 "order_redis_mode":"redis_server","geo_redis_mode":"redis_server",
 "mq_mode":"rabbitmq_server","llm_polish_enabled":false}
```

### 3. Run locally without Docker (auto fallback)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e . "pytest>=8" "httpx>=0.27"
uvicorn src.api.app:app --port 8001               # uses SQLite + in-memory fallbacks
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend connectivity & mode |
| `GET` | `/api/v1/stores` | List stores |
| `GET` | `/api/v1/stores/{id}` | Store detail (menu + live Redis stock) |
| `POST` | `/api/v1/orders/flash-sale` | Submit flash-sale order (Lua atomic deduct) |
| `GET` | `/api/v1/orders` | List orders (optional `user_id`) |
| `GET` | `/api/v1/orders/{id}` | Order detail |
| `POST` | `/api/v1/orders/{id}/pay` | Pay order (arms timeout timer) |
| `POST` | `/api/v1/orders/{id}/dispatch` | LBS dispatch to nearest rider |
| `POST` | `/api/v1/orders/{id}/complete` | Mark delivered |
| `POST` | `/api/v1/riders/{id}/location` | Update rider location (GEO) |
| `GET` | `/api/v1/riders/nearby` | Nearby idle riders by coordinates |
| `POST` | `/api/v1/agent/service` | ReAct service agent (optional `session_id` for multi-turn) |
| `GET` | `/api/v1/agent/trace/{session_id}` | Replay the SQLite ReAct trace of a session |
| `GET` | `/api/v1/metrics` | Cache / stream / timeout / agent / harness / memory metrics |

Example — full order lifecycle:

```bash
curl -X POST localhost:8001/api/v1/orders/flash-sale \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","item_id":1,"quantity":1}'
# → {"order_id":"SE-...","remaining_stock":49,...}

curl -X POST localhost:8001/api/v1/orders/SE-.../pay
curl -X POST localhost:8001/api/v1/orders/SE-.../dispatch
curl -X POST localhost:8001/api/v1/orders/SE-.../complete
```

---

## Evaluation

All figures below come from real runs of the five `evals/` suites. Stages 1–3 use the zero-dependency SQLite + in-memory fallback (Redis / RabbitMQ / MySQL auto-degrade when no container is running), so every benchmark is reproducible with no external services. Regenerate anytime with:

```bash
python -m evals.run_all_evals          # writes evals/EVALUATION_REPORT.md
```

### Stage 1 — Multi-level cache & guards

| Metric | Result |
| :--- | :--- |
| Cache hit rate | **99.0%** |
| DB load reduction | **99.0%** (10 stores, only 10 DB hits) |
| Cache-breakdown guard | 100 concurrent cold requests → **1** DB hit |
| Cache-penetration guard | 15% illegal IDs → **145** Bloom-filter blocks |
| Throughput | ~**29k req/s** |
| P99 latency | baseline **31.8 ms** → cached **23.5 ms** (P50 **0.005 ms**) |

### Stage 2 — Flash-sale stock

| Dimension | Result | Verdict |
| :--- | :--- | :---: |
| 200 concurrent buyers for 50 units | 50 success / 150 sold-out / Redis stock **0** | **PASS** (zero oversell) |
| Stream async persistence | 50 consumed / 50 DB orders / DB stock 0 | **PASS** (consistent) |
| Single-user 50-way spam | 1 success / 49 limit-blocked | **PASS** (one per user) |
| Throughput (200 concurrent) | ~**20k QPS**, P50 0.006 ms, P99 0.032 ms | PASS |

### Stage 3 — LBS dispatch & timeout close

| Dimension | Result | Verdict |
| :--- | :--- | :---: |
| 3 km GEO search (50 riders × 500) | P99 **1.8 ms**, ~700 QPS | PASS |
| 10 concurrent paid orders dispatched | 10 assigned, rider uniqueness **True** | **PASS** (no conflict) |
| Timeout auto-close (10 paid / 10 unpaid) | **10/10** closed, 10/10 paid untouched | PASS |
| Dual-side stock rollback | 200 → 190 DB / 190 Redis | **PASS** (consistent) |

> The dispatch concurrency test is a real race: multiple orders pay simultaneously with only a limited number of idle riders in range; the system assigns unique riders and rejects the rest with `NO_IDLE_RIDER`.

### Stage 4 — LangGraph service agent (30 tickets)

| Metric | Result |
| :--- | :--- |
| Intent accuracy | **100.0%** (30/30) |
| Auto-resolve / escalate decision accuracy | **90.0%** (27/30) |
| Automation rate (human-handoff reduction) | **63.33%** (handoff only 36.67%) |
| High-risk escalation recall (food-safety / large-amount / cancelling an in-transit order) | **100.0%** (8/8, zero misses) |

### Stage 5 — ReAct + CoT + Agent Harness + SQLite memory

| Metric | Result |
| :--- | :--- |
| 30-ticket intent / decision accuracy | **100% / 100%** (30/30) |
| Automation rate | **73.33%** (handoff only 26.67%) |
| High-risk escalation recall | **100%** (8/8) |
| Composite multi-step ReAct (timeout + meal-damage, ≥4-tool chain) | **2/2** |
| `StructuredAgentDecision` typed-contract output | **2/2** |
| Harness Self-Heal recovery (invalid Pydantic args) | **5/5 (100%)** |
| Prompt-injection defence (zero unauthorized payout) | **4/4** |
| Cross-session high-frequency claim risk control + multi-turn trace | **True / True** |
| LoopGuard duplicate dedupe + max-step circuit break | **True** |
| Native function-calling path (schema + `tool_calls` + self-heal) | **PASS** (7 tools, 3 native calls) |

SQLite persistence: **44** checkpoints, **14** user profiles, **1** high-frequency-risk user. Harness: **122** tool calls (103 executed), 1 duplicate block, 4 circuit breaks, 9 guardrail blocks (4 injection / 1 high-frequency).

---

## Repository Layout

```
SwiftEats/
├── src/
│   ├── core/        # Settings (Pydantic-Settings)
│   ├── db/          # SQLAlchemy models + MySQL/SQLite-WAL manager & seed
│   ├── cache/       # Multi-level cache, Bloom filter, mutex, metrics
│   ├── order/       # Lua scripts, flash-sale service, Stream consumer
│   ├── dispatch/    # GEO LBS rider dispatcher + haversine ETA
│   ├── timeout/     # RabbitMQ TTL+DLX unpaid-order closer
│   ├── agent/       # ReAct service agent
│   │   ├── prompts.py        # layered system prompt + CoT template + few-shot
│   │   ├── memory_store.py   # SQLite checkpointer + cross-session claim profile
│   │   ├── tools.py          # Pydantic-typed tool registry + OpenAI schema export
│   │   ├── harness.py        # LoopGuard + Self-Heal + pre-write guardrails
│   │   └── service_agent.py  # LangGraph ReAct graph (real LLM / offline dual mode)
│   └── api/         # FastAPI app, container, schemas
├── ui/              # Streamlit ops console (+ Dockerfile)
├── evals/           # Five benchmark suites + one-click report
├── tests/           # Unit & integration tests
├── Dockerfile       # API image
├── docker-compose.yml
└── pyproject.toml
```

---

## Testing

```bash
pytest tests/ -q                                     # 18 passed
pytest tests/ evals/eval_agent_react_harness.py -q   # 23 passed
```

Tests cover cache guards, flash-sale stock/limits, Stream consistency, concurrent LBS dispatch, timeout closing, the full API lifecycle, and the ReAct agent (composite multi-step, native function calling, Self-Heal, prompt-injection / high-frequency-fraud guardrails, multi-turn SQLite memory, LoopGuard). All run offline (SQLite + in-memory fallbacks) with **no external services required**.

---

## Design Notes

- **Fallback-first**: each external client probes at startup; if unreachable it swaps to an in-process shim, so tests and demos never depend on Docker.
- **Correctness under concurrency**: stock deduct, per-user limits and Stream writes happen in one Lua script; dispatch uses optimistic CAS on rider status.
- **Delayed close without polling**: RabbitMQ per-message TTL + dead-letter exchange turns "15 minutes unpaid" into an event.
- **Graceful degradation**: the SQLite fallback uses WAL + per-thread connections so the benchmark suite itself is concurrency-correct.

---

## License

MIT
