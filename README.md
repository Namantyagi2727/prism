# Prism · LLM gateway

Prism routes chat completions across Ollama, Claude and OpenAI-compatible APIs. It tracks cost, enforces monthly team budgets and can redact personal data before a request reaches a provider.

[Try the failover simulation](https://www.namantyagi.dev/work/prism) · [Run locally](#running-it-locally) · [Architecture](docs/architecture.md) · [Resume long chats](docs/resume.md)

## What happens when a model goes offline?

![Example request for fast. Ollama is unavailable, OpenAI answers and Prism never calls Claude.](docs/fast-route.svg)

An app asks for `fast`. In this example, Ollama is unreachable. Prism tries OpenAI next and gets a reply, so Claude never receives the request. After repeated failures, the circuit breaker lets later requests skip the unhealthy provider.

**The first chunk is the cutoff.** When streaming, Prism waits for a provider’s first chunk before handing the stream to the app. If the provider fails before that point, Prism can try the next route. Once the stream starts, it won’t switch models halfway through an answer.

[Read the router](src/prism/core/router.py) · [See the routing tests](src/tests/unit/test_router.py) · [Inspect the circuit breaker](src/prism/core/circuit_breaker.py)

## Using an existing app

Keep the OpenAI Python client. Set its base URL to Prism, use a Prism key and choose a configured model. Prism supports chat completions. Other OpenAI endpoints, including embeddings, are outside its scope.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<your Prism API key>")
reply = client.chat.completions.create(
    model="fast", messages=[{"role": "user", "content": "Hello"}]
)
```

## What the tests cover

`uv run --extra dev python scripts/check_dropin.py` starts Prism and calls it
with the unmodified `openai` package: replies, streams, tool calls, failover, a
budget running out, an app hanging up and Redis going down. It needs Docker, and Ollama with
`llama3.2:3b`. Ollama is real in that run. Claude is played by a local stand-in
built from the public API docs, so it's free and needs no key.

With `--live` it calls the real Claude API. **All 16 checks passed on 2026-12-24**,
with Claude Haiku 5.5 and Opus 5.6, for about three cents. The provider for other
OpenAI-format APIs is covered by unit tests only. None of these checks use Resume. It
was measured with the real Claude on its own, see the [Resume evaluation](docs/resume.md).

## Returning to a long chat

When a provider’s cache expires, sending the whole conversation again can get expensive. The optional Resume feature summarizes older messages and keeps the recent ones verbatim. It’s off by default.

[Read the setup, cost measurements and limitations](docs/resume.md)

<details>
<summary>Compare the saved Resume costs for two chat lengths</summary>

Measured on 2026-12-24 with the real Claude: Opus 5.6 answered and Haiku 5.5 wrote
the summaries. The chats are made up, and the break was simulated: nothing was in
the cache, and Prism was told the last visit was three hours ago. Ordinary 5-minute
caching and Resume were measured that way. The other figures are worked out from the
measured sizes and the list prices.

One chat of 204,000 tokens, half talk and half logs, with Prism's default settings:

| Cost of the next message, without the answer | Within 5 minutes | After 30 minutes | After 3 hours |
|---|---|---|---|
| Send everything, no caching | $0.82 | $0.82 | $0.82 |
| Ordinary caching, 5 minutes | $0.04 | $1.02 | $1.02 |
| Ordinary caching, 1 hour | $0.04 | $0.04 | $1.63 |
| 5-minute cache, kept alive every 4 min | $0.04 | $0.33 | $1.83 |
| 1-hour cache, kept alive every 55 min | $0.04 | $0.04 | $0.17 |
| Resume | $0.04 | $0.14 | $0.14 |

24 chats of about 16,000 tokens, with **changed settings**:

| Cost of the next message, without the answer | Within 5 minutes | After 30 minutes | After 3 hours |
|---|---|---|---|
| Send everything, no caching | $0.065 | $0.065 | $0.065 |
| Ordinary caching, 5 minutes | $0.005 | $0.082 | $0.082 |
| Ordinary caching, 1 hour | $0.006 | $0.006 | $0.131 |
| 5-minute cache, kept alive every 4 min | $0.005 | $0.027 | $0.146 |
| 1-hour cache, kept alive every 55 min | $0.006 | $0.006 | $0.015 |
| Resume | $0.005 | $0.033 | $0.033 |

- **You wouldn't get this second table with the defaults.** Prism writes no summary for
  a chat under 20,000 tokens, so these would have cost the same as with ordinary
  caching. For the test the limit was lowered to 12,000 tokens, and less was kept
  word for word.

The long chat lost details after summarization. [Read the quality and latency tradeoffs](docs/resume.md) before enabling Resume.

</details>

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
With Resume on, the database also holds summaries of chats.

Prism needs a few seconds to start. Then make a team and a key, using the
`ADMIN_SECRET` from your `.env`:

```bash
ADMIN_SECRET="<the value from .env>"
curl -X POST localhost:8000/admin/teams -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"name": "me"}'
curl -X POST localhost:8000/admin/keys -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"team_id": "<id from above>"}'
```

Use the returned key in the [Python example](#using-an-existing-app).

The `fast` model tries Ollama, then OpenAI, then Claude. Models in
[`prices.toml`](src/prism/core/prices.toml) can also be called by their own
name. `mock-fast` returns canned replies for load tests; nothing else ever does.

`OPENAI_BASE_URL` can point at another service that speaks the OpenAI format,
but its models don't work by name yet: any model that isn't in `prices.toml`
gets a 404 until you add a row for it to the `model_routes` table by hand. There
is no admin route for that. Prism doesn't know what it costs, so a team with a
budget can't use it. New teams start with a budget of $50. To allow such a
model, send `{"monthly_budget_usd": null}` to `PATCH /admin/teams/<team id>`.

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
| Deployment target | Docker Compose for development, one small Kubernetes server otherwise | A managed cluster with several copies | [The Kubernetes files](deploy/k8s/README.md) have been tested on a local cluster only, and Prism isn't running publicly yet. One copy, because the circuit breaker and the summaries planned ahead live inside one process. |
| Self-hosted model | Ollama, not vLLM | vLLM | No GPU needed; runs via Metal on Apple Silicon with an OpenAI-compatible API out of the box. |
| Caching | Exact matches only, kept per team | A semantic cache that also matches similar questions | An earlier version had one, never switched on, and it has been removed. A similar question isn't the same question, so it can return a wrong answer with full confidence. |
| Unsupported fields | Refuse, and name the field | Drop them quietly | Claude, for example, no longer accepts `temperature`. An app that sends it should hear that, not get different behaviour without knowing. |
| Personal data | Replace it by default; each key can choose `redact`, `block` or `off`, which also turns off the prompt-injection check | Refuse every request that has any | Refusing breaks ordinary work. People's names are left alone, because finding them reliably takes a slow model that also flags ordinary words. |
| Prices | One file with the source and date checked ([`prices.toml`](src/prism/core/prices.toml)) | Numbers in the code | Local Ollama models are free. Any other model that isn't in the file shows "price unknown", never $0. |
| Circuit breaker | Hand-rolled state machine (closed/open/half-open, 3-failure threshold, 30s cooldown, then one test request) | `pybreaker` library | Built this one component from scratch deliberately, to demonstrate understanding of the pattern rather than just importing it. Everywhere else in the stack uses standard libraries. |
| Prompt-injection detection | Regex/heuristic scorer | Fine-tuned classifier / LLM-as-judge | Honest about its limits, fast, no added inference cost. A first version, not a permanent choice. |
| Admin UI | Custom server-rendered dashboard (Jinja2 + vanilla JS + inline SVG) | Streamlit | Ended up more built-out than the original "minimal, don't let it eat the timeline" plan — four tabs, real aggregation queries, hand-rolled charts — because it doubles as a demonstration of frontend fundamentals without a framework or build step. |

## Benchmarks

The [July 2026 load test](src/tests/load/README.md) used mock OpenAI and Anthropic providers. Both latency runs missed the 50 ms p95 target. The request path has since changed, so those measurements can’t establish current performance.

One real bug this load test found and fixed: `auth.py`'s rate limiter and
`cache.py`'s exact cache each opened a **new Redis connection per
request** instead of reusing a shared pool. Under load Redis started closing
them, and requests failed. Fixed by adding one module-level shared client
(`src/prism/core/redis_client.py`), mirroring
the pattern the Postgres engine already used correctly.

## Running it on Kubernetes

[`deploy/k8s`](deploy/k8s/README.md) has everything for one server: an entrance that
only lets the chat address, the health check and a public status page through,
migrations as a step of their own, nightly backups and alert rules. So far it has run
on a local cluster only.

`GET /status` works without Kubernetes too. It shows uptime, requests, response times,
who answered and today's cost, and nothing about teams or keys.

## What I'd change at real scale

- **Now**: single FastAPI process, single Postgres primary, single Redis
  instance.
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
- **Budgets can be overshot somewhat.** While requests run, Prism sets aside an
  estimate of what each may cost, and turns down another one if together they might
  use up the budget. But a request on its own only needs something to be left, even
  if it costs more than that, and an estimate can be too low. A team with a budget can't use a model whose price isn't known. For other
  teams those requests can't be counted, and the dashboard says how
  many there were.
