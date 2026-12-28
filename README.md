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
OpenAI-format APIs is covered by unit tests only. None of these checks use Resume. It
was measured with the real Claude on its own, see below.

## Resume: coming back to a long chat

Providers cache a chat's history for a while, so the next message is cheap. When
the cache expires, the next message pays for the whole history again. On Claude
Opus 5.6 a chat with 200,000 tokens of history costs about $0.04 to continue
while it's cached, and about $1.00 after five quiet minutes, by the
[published prices](https://platform.claude.com/docs/en/about-claude/pricing) and
without the reply.

With Resume on, Prism notices that a long chat has gone cold. A cheap model
summarises the old part once, the recent messages stay word for word, and the
shorter chat is sent from then on. The app keeps sending its full history and
changes nothing.

It's off by default. Once Prism is [running](#running-it-locally), turn it on for
a key, with the `id` you got when you made it:

```bash
ADMIN_SECRET="<the value from .env>"
curl -X PATCH "localhost:8000/admin/keys/<key id>" -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"resume_mode": "on_return"}'
```

| `resume_mode` | When the summary is written | The catch |
|---|---|---|
| `off` | Never | |
| `on_return` | When a cold chat gets a new message | That message waits for the summary. After 30 seconds Prism stops waiting and sends the chat as it was, at full price |
| `ahead` | As soon as a long chat goes cold | Usually no wait, but it's paid for even if nobody comes back. After a restart, or when 200 chats are already planned, the chat is summarised when it returns, as with `on_return` |

Every reply says in `prism_metadata.resume` whether a summary was used. If one was,
it gives the tokens and cost before and after. If not, it says why, except when the
answer came from Prism's own cache. The "before" is an estimate, since the full chat
wasn't sent. In the live runs below it was between 19% too low and 11% too high.
Send the header `X-Prism-Resume: off` to skip it for one request.

**What it saves and what it loses**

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
- **At 16,000 tokens it lost next to nothing.** 113 of 118 questions about the 24
  chats were answered right with the full history, and 113 with Resume. One answer
  was lost and one gained. The true difference is probably within 2.5 points either
  way.
- **At 204,000 tokens it did lose details.** Only five questions were asked, too few
  for a score. The rules marked four right with the full history and three with
  Resume. Read by a person, all five were sound with the full history and three were
  worse with Resume. Claude no longer knew which component a warning came from. It
  said a setting was still waiting for a restart that had already happened. And it
  wasn't sure whether a day had been set for a meeting. The longer the chat, the more
  a summary of the same size has to leave out.
- **The wait is noticeable.** For the 24 chats, coming back took 17.5 seconds in the
  middle case with Resume and 4.5 without. The long chat took 13.9 and 7.2. The
  summary itself took 12.4 seconds in the middle case of the 24 and 29.9 at worst.
  After 30 seconds Prism stops waiting and sends the whole chat at full price. That
  didn't happen here, but it came close once.

The chats, the rules for marking, every answer and the full tables are in
[`evals/resume`](evals/resume/README.md).

**When it doesn't help**

- **The chat is still cached.** Ordinary prompt caching is already cheap, and
  changing the chat would throw that away. Prism leaves it alone.
- **Gaps of an hour or so, if you can plan for them.** Claude also sells a one-hour
  cache, at a higher price to write. If people usually return within the hour, the
  next message costs less than with Resume, and nothing is lost. If they then carry
  on, it depends on the length. Coming back after 30 minutes and sending five more
  messages came to $0.17 with Resume and $0.27 with the one-hour cache at 204,000
  tokens, but to $0.050 and $0.040 at 16,000. Renewing that cache with a small
  request every 55 minutes keeps the next message cheaper for longer: nearly three
  hours at 204,000 tokens and about eight at 16,000. Prism doesn't offer either yet.
- **Short chats, local models and most chats with a cheap model.** There's too
  little to save. No summary is written for a chat under 20,000 tokens. If a local
  model comes first for a request, Prism sends it everything, even when Claude ends
  up answering.
- **Chats with images or files in the old part.** A summary would lose them, so
  they are sent whole.
- **When every detail matters.** A summary loses things. The user's own short
  messages are kept word for word next to it, the newest 4,000 tokens or so. That
  helps, but not everything survives.

The summary model reads the old part of the chat. By default that's Claude Haiku
5.5, whichever provider the chat itself uses, so check that you're happy for it
to see the text. `RESUME_SUMMARY_MODEL` changes it, and a local Ollama model works
if its context is large enough. Summaries are stored in Postgres for 30 days after
a chat was last used. Revoking a key doesn't delete its summaries.

Claude Code can [shorten its own long chats while they sit idle](https://code.claude.com/docs/en/prompt-caching).
Resume brings a similar idea to any app that goes through Prism.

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

## Running it on Kubernetes

[`deploy/k8s`](deploy/k8s/README.md) has everything for one server: an entrance that
only lets the chat address, the health check and a public status page through,
migrations as a step of their own, nightly backups and alert rules. So far it has run
on a local cluster only.

`GET /status` works without Kubernetes too. It shows uptime, requests, response times,
who answered and today's cost, and nothing about teams or keys.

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
- **Budgets can be overshot somewhat.** While requests run, Prism sets aside an
  estimate of what each may cost, and turns down another one if together they might
  use up the budget. But a request on its own only needs something to be left, even
  if it costs more than that, and an estimate can be too low. A team with a budget can't use a model whose price isn't known. For other
  teams those requests can't be counted, and the dashboard says how
  many there were.
