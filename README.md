# SwiftEats 🍱

**SwiftEats** is a high-concurrency food-delivery backend built to demonstrate production-grade patterns for flash sales, LBS rider dispatch, delayed order-timeout handling, and an LLM-powered customer-service agent — all wired into a five-container stack that boots with a single command.

The system is designed around a simple premise: every hot path must stay correct under concurrency and gracefully degrade to an in-process fallback when Redis / RabbitMQ / MySQL are unavailable, so the same codebase runs both in a full Docker stack and in a zero-dependency offline test suite.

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
| **Smart service agent** | LangGraph state machine: intent → order lookup → policy action / human escalation | 100% intent & decision accuracy on 30 tickets |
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
| `POST` | `/api/v1/agent/service` | Smart customer-service agent |
| `GET` | `/api/v1/metrics` | Cache / stream / timeout metrics |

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

All figures below come from real runs of the four `evals/` suites. Stages 2–3 were executed against the **live Redis + RabbitMQ containers**; stages 1 and 4 (cache and agent) run on the zero-dependency SQLite fallback. Regenerate anytime with:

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
| Throughput | ~**27k req/s** |
| P99 latency | baseline **33.7 ms** → cached **25.3 ms** (P50 **0.005 ms**) |

### Stage 2 — Flash-sale stock (live Redis)

| Dimension | Result | Verdict |
| :--- | :--- | :---: |
| 200 concurrent buyers for 50 units | 50 success / 150 sold-out / Redis stock **0** | **PASS** (zero oversell) |
| Stream async persistence | 50 consumed / 50 DB orders / DB stock 0 | **PASS** (consistent) |
| Single-user 50-way spam | 1 success / 49 limit-blocked | **PASS** (one per user) |
| Throughput (200 concurrent) | ~**3.9k QPS**, P50 1.27 ms, P99 9.66 ms | PASS |

### Stage 3 — LBS dispatch & timeout close (live Redis + RabbitMQ)

| Dimension | Result | Verdict |
| :--- | :--- | :---: |
| 3 km GEO search (50 riders × 500) | P99 **3.5 ms**, ~405 QPS | PASS |
| 10 concurrent paid orders dispatched | 10 assigned, rider uniqueness **True** | **PASS** (no conflict) |
| Timeout auto-close (10 paid / 10 unpaid) | **10/10** closed, 10/10 paid untouched | PASS |
| Dual-side stock rollback | 200 → 190 DB / 190 Redis | **PASS** (consistent) |

> The dispatch concurrency test is a real race: 8 orders pay simultaneously with only 4 idle riders in range; the system assigns exactly 4 unique riders and rejects the rest with `NO_IDLE_RIDER`.

### Stage 4 — LangGraph service agent (30 tickets)

| Metric | Result |
| :--- | :--- |
| Intent accuracy | **100.0%** (30/30) |
| Auto-resolve / escalate decision accuracy | **100.0%** (30/30) |
| Automation rate (human-handoff reduction) | **73.33%** (handoff only 26.67%) |
| High-risk escalation recall (food-safety / large-amount / cancelling an in-transit order) | **100.0%** (8/8, zero misses) |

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
│   ├── agent/       # LangGraph customer-service agent
│   └── api/         # FastAPI app, container, schemas
├── ui/              # Streamlit ops console (+ Dockerfile)
├── evals/           # Four benchmark suites + one-click report
├── tests/           # 14 unit & integration tests
├── Dockerfile       # API image
├── docker-compose.yml
└── pyproject.toml
```

---

## Testing

```bash
pytest tests/ -v
```

14 tests cover cache guards, flash-sale stock/limits, Stream consistency, concurrent LBS dispatch, timeout closing, and the full API lifecycle. All run offline (SQLite + in-memory fallbacks) with **no external services required**.

---

## Design Notes

- **Fallback-first**: each external client probes at startup; if unreachable it swaps to an in-process shim, so tests and demos never depend on Docker.
- **Correctness under concurrency**: stock deduct, per-user limits and Stream writes happen in one Lua script; dispatch uses optimistic CAS on rider status.
- **Delayed close without polling**: RabbitMQ per-message TTL + dead-letter exchange turns "15 minutes unpaid" into an event.
- **Graceful degradation**: the SQLite fallback uses WAL + per-thread connections so the benchmark suite itself is concurrency-correct.

---

## License

MIT
