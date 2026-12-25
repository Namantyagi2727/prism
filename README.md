# Prism — LLM Gateway & Control Plane

A proxy that sits between your applications and the LLM providers you use:
self-hosted Ollama, Claude, and OpenAI or one other API in its format. It adds
cost tracking, automatic failover, guardrails for personal data and prompt
injection, exact caching, and a monthly budget per team. An app that uses the
`openai` Python package for chat completions changes its address and key, and
its model name if Prism doesn't know it. Other OpenAI endpoints, such as
embeddings, aren't supported.

See [`docs/architecture.md`](docs/architecture.md) for the diagrams below with
more detail.

### What has been checked, and how

`uv run --extra dev python scripts/check_dropin.py` starts Prism and calls it
with the unmodified `openai` package: replies, streams, tool calls, failover, a
budget running out, an app hanging up and Redis going down. It needs Docker, and Ollama with
`llama3.2:3b`. Ollama is real in that run. Claude is played by a local stand-in
built from the public API docs, so it's free and needs no key.

With `--live` it calls the real Claude API. **All 16 checks passed on 2026-12-24**,
with Claude Haiku 5.5 and Opus 5.6, for about three cents. The provider for other
OpenAI-format APIs is covered by unit tests only.

## Why this exists

Teams that call LLM providers directly from their apps can run into the same
problems: unpredictable cost, no view of failures, personal data and prompt
injection reaching a provider, no backup when a provider goes down, and no way
to swap models without touching application code. LiteLLM, Portkey, Helicone and
Kong AI Gateway work on the same problem. Prism is a small, working version of
the idea, with its tradeoffs written down.

## Architecture

### Request flow

Every call to `/v1/chat/completions` passes through the same pipeline.
A used-up budget, a guardrail block and an exact-cache hit all end early and
skip the provider call (and its cost) entirely.

```mermaid
flowchart TD
    Client(["Client<br/>(openai SDK, base_url=prism)"]) -->|"POST /v1/chat/completions"| Auth

    Auth["Auth<br/>hash key + Redis per-minute rate limit"] -->|invalid/revoked key| Reject401(["401 Unauthorized"])
    Auth -->|over rate limit| Reject429(["429 Rate Limited"])
    Auth -->|ok| Budget

    Budget{"Monthly budget left?"} -->|no| Reject429b(["429 Budget used up"])
    Budget -->|yes| Guardrail

    Guardrail["Guardrail pre-check<br/>replaces personal data, looks for prompt injection"] -->|refused| Block(["400 Blocked<br/>+ logged with reason"])
    Guardrail -->|ok| CacheLookup

    CacheLookup{"Exact cache hit?<br/>Redis, one team's own entries,<br/>SHA-256 of the whole request"}
    CacheLookup -->|yes| CacheHit(["200 Response<br/>cache_hit=true, cost=$0"])
    CacheLookup -->|no| Router

    Router["Router<br/>priority-ordered fallback chain + circuit breaker"] --> Provider
    Provider["Provider call<br/>Ollama / OpenAI-compatible / Claude"]
    Provider -->|success| CostLog
    Provider -->|failure, provider marked, try next in chain| Router
    Provider -->|all providers exhausted| Reject503(["503 All providers failed"])

    CostLog["Cost calc (token count × price table)<br/>+ write request_log row<br/>+ add to the team's spend"] --> CacheWrite
    CacheWrite["Cache write<br/>Redis exact, 1h TTL"] --> Response(["200 Response<br/>+ prism_metadata block"])
```

### Infrastructure

Everything except Ollama runs in `docker-compose`. Ollama runs on the host
(Metal-accelerated on Apple Silicon) — the app reaches it over the network
like any other provider.

```mermaid
graph LR
    subgraph host["Host machine"]
        Ollama["Ollama<br/>llama3.2:3b"]
    end

    subgraph compose["docker-compose"]
        App["app<br/>FastAPI / Prism"]
        Postgres[("postgres")]
        Redis[("redis")]
        Jaeger["jaeger<br/>trace UI"]
        Prometheus["prometheus<br/>metrics scrape"]
        Grafana["grafana<br/>dashboards"]
    end

    App -->|SQL, asyncpg| Postgres
    App -->|cache + rate limit| Redis
    App -->|OTLP spans| Jaeger
    App -.->|chat, HTTP| Ollama
    App -.->|chat, HTTPS| Cloud["Claude API,<br/>OpenAI-compatible APIs"]
    Prometheus -->|scrape /metrics/ every 15s| App
    Grafana -->|query| Prometheus
```

An admin dashboard (`GET /admin/dashboard`, HTTP Basic Auth) gives a
four-tab view — Overview, Cost & Teams, Performance, Safety — over the
trailing 24h, built with hand-rolled vanilla JS and inline SVG charts (no
chart library, no build step) alongside the Grafana operational
dashboards.

## Screenshots

<table>
<tr>
<td><img src="docs/screenshots/dashboard-overview.png" alt="Admin dashboard — Overview tab" width="420"></td>
<td><img src="docs/screenshots/dashboard-cost.png" alt="Admin dashboard — Cost & Teams tab" width="420"></td>
</tr>
<tr>
<td><img src="docs/screenshots/dashboard-performance.png" alt="Admin dashboard — Performance tab" width="420"></td>
<td><img src="docs/screenshots/dashboard-safety.png" alt="Admin dashboard — Safety tab" width="420"></td>
</tr>
<tr>
<td colspan="2"><img src="docs/screenshots/grafana.png" alt="Grafana operational dashboard" width="860"></td>
</tr>
</table>

*The admin dashboard's four tabs and the Grafana dashboard. Taken in July 2026,
when "openai" was a mock provider: the costs shown were never spent, and some
labels and the way errors are counted have changed since.*

## Key design decisions

| Decision | Choice made | Alternative | Why |
|---|---|---|---|
| Deployment target | Docker Compose, local only | Kubernetes (EKS) + Terraform | Deliberately scoped out — see [What I'd change](#what-id-change-at-real-scale). Local keeps the loop fast and the whole system demoable without cloud spend; the tradeoff is real and stated, not hidden. |
| Self-hosted model | Ollama, not vLLM | vLLM | No GPU needed; runs via Metal on Apple Silicon with an OpenAI-compatible API out of the box. |
| Caching | Exact matches only, kept per team | A semantic cache that also matches similar questions | An earlier version had one, never switched on, and it has been removed. A similar question isn't the same question, so it can return a wrong answer with full confidence. |
| Unsupported fields | Refuse, and name the field | Drop them quietly | Claude, for example, no longer accepts `temperature`. An app that sends it should hear that, not get different behaviour without knowing. |
| Personal data | Replace it by default; each key can choose `redact`, `block` or `off`, which also turns off the prompt-injection check | Refuse every request that has any | Refusing breaks ordinary work. People's names are left alone, because finding them reliably takes a slow model that also flags ordinary words. |
| Prices | One file with the source and date checked ([`prices.toml`](src/prism/core/prices.toml)) | Numbers in the code | Local Ollama models are free. Any other model that isn't in the file shows "price unknown", never $0. |
| Circuit breaker | Hand-rolled state machine (closed/open/half-open, 3-failure threshold, 30s cooldown, then one test request) | `pybreaker` library | Built this one component from scratch deliberately, to demonstrate understanding of the pattern rather than just importing it. Everywhere else in the stack uses standard libraries. |
| Prompt-injection detection | Regex/heuristic scorer | Fine-tuned classifier / LLM-as-judge | Honest about its limits, fast, no added inference cost. A first version, not a permanent choice. |
| Admin UI | Custom server-rendered dashboard (Jinja2 + vanilla JS + inline SVG) | Streamlit | Ended up more built-out than the original "minimal, don't let it eat the timeline" plan — four tabs, real aggregation queries, hand-rolled charts — because it doubles as a demonstration of frontend fundamentals without a framework or build step. |

## Benchmarks

**These were measured on 14 July 2026**, when the OpenAI and Anthropic providers
were still mocks. Much of the request path has changed since, and they haven't
been measured again yet. They come from a Locust load test: see
[`src/tests/load/README.md`](src/tests/load/README.md) for the run procedure.
Machine: M4 Pro, single `uvicorn` process, no distributed Locust workers.

| Metric | Result |
|---|---|
| Combined throughput, 50 users, 2 minutes | 245 req/s, no failed requests out of 29,357 |
| Response time with instant mock replies, 10 users, 20 seconds | p50 25ms, p95 85ms |
| Response time with instant mock replies, 50 users, 1 minute | p50 130ms, p95 250ms, p99 340ms. The target was a p95 under 50ms, and both runs missed it |
| Response time with real Ollama replies, in the combined run | avg 750ms, p95 1300ms, over 144 requests |
| **Ollama unreachable, 50 users, 2 minutes** | 164 of 165 `fast` requests were still answered, by a mock provider. This shows failover working under load, not two real providers |

One real bug this load test found and fixed: `auth.py`'s rate limiter and
`cache.py`'s exact cache each opened a **new Redis connection per
request** instead of reusing a shared pool. Under load Redis started closing
them, and requests failed. Fixed by adding one module-level shared client
(`src/prism/core/redis_client.py`), mirroring
the pattern the Postgres engine already used correctly.

## Running it locally

```bash
cp .env.example .env
```

Open `.env` and add your provider keys and an `ADMIN_SECRET` of at least 16
characters. A provider without a key is skipped. Then start everything and
create the tables:

```bash
docker-compose up -d
uv run alembic upgrade head
```

This brings up the app, Postgres, Redis, Jaeger, Prometheus, and Grafana.
Ollama runs separately on the host (`ollama serve`, with `llama3.2:3b` pulled)
since it isn't containerized. On Linux it also has to listen where containers
can reach it, which is Docker's own address, usually `OLLAMA_HOST=172.17.0.1`.

Everything is reachable from this computer only. Postgres and Grafana use
well-known passwords. Redis, Prometheus, Jaeger and Prism's own `/metrics` and
`/docs` have no login at all. Change that before opening any port to a network.

Then make a team and a key, using the `ADMIN_SECRET` from your `.env`:

```bash
ADMIN_SECRET="<the value from .env>"
curl -X POST localhost:8000/admin/teams -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"name": "me"}'
curl -X POST localhost:8000/admin/keys -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"team_id": "<id from above>"}'
```

and use it from any app:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<key from above>")
reply = client.chat.completions.create(
    model="fast", messages=[{"role": "user", "content": "Hello"}]
)
```

The `fast` model tries Ollama, then OpenAI, then Claude. Models in
[`prices.toml`](src/prism/core/prices.toml) can also be called by their own
name. `mock-fast` returns canned replies for load tests; nothing else ever does.

`OPENAI_BASE_URL` can point at another service that speaks the OpenAI format,
but its models don't work by name yet: any model that isn't in `prices.toml`
gets a 404 until you add a row for it to the `model_routes` table by hand. There
is no admin route for that. Prism doesn't know what it costs, so a team with a
budget can't use it. New teams start with a budget of $50. To allow such a
model, send `{"monthly_budget_usd": null}` to `PATCH /admin/teams/<team id>`.

Cloud deployment (EKS, Terraform, RDS, ElastiCache) was scoped out of this
build on purpose — see the deployment row in
[Key design decisions](#key-design-decisions) — not because it wasn't
considered, but because a fast local loop mattered more for this project's
goals than a teardown-able cloud environment would have added.

## What I'd change at real scale

- **Now**: single FastAPI process, single Postgres primary, single Redis
  instance — sized for the load test above (hundreds of req/s), not
  Google-scale traffic.
- **At real scale**: Postgres read replicas for the analytics/dashboard
  queries, Redis Cluster instead of single-node, horizontal autoscaling
  keyed on request latency/queue depth, and a queue (SQS/Kafka) to
  decouple cost-calculation/logging from the hot request path if that
  ever became the bottleneck.
- **Failure domains, stated explicitly rather than left to guesswork**:
  Postgres down currently fails auth closed — no key validation, no
  requests served. That's deliberate. With Redis down, requests still work:
  the cache is skipped and each process counts rate limits by itself, so
  the limit is looser when several processes run.
- **Budgets can be overshot slightly.** The check happens before a request
  starts, so requests already running when the money runs out will finish.
  A team with a budget can't use a model whose price isn't known. For other
  teams those requests can't be counted, and the dashboard says how
  many there were.
