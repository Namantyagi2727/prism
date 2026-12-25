# Prism — Architecture

Two views of the system: how a single request flows through the gateway, and
how the pieces are deployed together.

## Request Flow

Every call to `/v1/chat/completions` passes through the same pipeline. A
used-up budget, a guardrail block and an exact-cache hit all end early and skip
the provider call (and its cost) entirely.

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

**Notes:**
- The circuit breaker (closed/open/half-open, threshold 3 failures, 30s
  cooldown) sits inside the Router step — an open circuit for a provider
  skips straight to the next one in the chain without attempting the call.
  After the cooldown (half-open), one test request goes through: if it works
  the circuit closes, if it fails the cooldown starts again.
  An outage counts, and so does a stream that never starts. A rate limit, a
  refused request and a long reply don't, because one app could cause those for
  everyone.
- `prism_metadata` on every successful reply reports `provider_used`, `model`,
  `cache_hit`, `fallback_triggered`, `redacted`, `cost_usd` and `latency_ms`.
  In a stream, the first chunk says who is answering and the last one adds the
  cost. The dashboard reads the same facts from `request_log`.
- Prices live in `src/prism/core/prices.toml`, with their source and the day they
  were checked. Ollama is free. Any other model that isn't listed gets
  `"cost_usd": null` and `"cost_note": "price unknown"`, never $0.
- Personal data is found by its shape, so some ordinary values are replaced too.
  A version such as `1.2.3.4` looks like an IP address.
- A stream can fail over until its first chunk arrives. After that a failure is
  sent to the app as an error, never passed off as a short reply.
- A provider that can't honour a field in the request is skipped. If none can,
  the app gets a 400 that names the field.
- Requests already running when a budget runs out are allowed to finish, so a
  team can end up slightly over.
- If the app hangs up on a stream, a free model is stopped at once. A paid reply
  is read for up to 15 more seconds, because providers only say what it cost at
  the very end. If that isn't enough, the logged cost is an estimate and marked
  as one. It includes Claude's own running estimate of how much it has thought.
- If the app hangs up on a request that isn't streamed, the model finishes the
  reply anyway, and the full cost is logged.
- A paid request that times out is logged with an estimate: the prompt, plus what
  the model could write in that time at 100 tokens a second, up to the request's
  own token limit, or 16,000 for Claude if it has none. A stream that times out
  before its first word is logged with its prompt only.
- A team with a budget can't use what Prism doesn't know the price of: a
  non-standard `service_tier`, or a model without a price. Such a model is
  skipped if the route has others.
- Redis is optional. Without it there is no cache, and each Prism process counts
  rate limits by itself.

## Infrastructure Topology

Everything except Ollama runs in `docker-compose`. Ollama runs on the host
(Metal-accelerated on Apple Silicon) — the app reaches it over the network
like any other provider, which is why it's drawn outside the compose
boundary.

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

**Notes:**
- `app` depends on `postgres`, `redis`, and `jaeger` being healthy before it
  starts (`docker-compose.yml` healthchecks); `prometheus` depends on `app`;
  `grafana` depends on `prometheus` and comes with the Prism dashboard
  auto-provisioned.
- The admin dashboard (`/admin/dashboard`) queries `postgres` directly — it
  isn't a separate service, just another route on `app`.
