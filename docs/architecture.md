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
- The body of a request is only read once its key has been checked, so someone
  without a key can't fill Prism's memory.
- A provider that can't honour a field in the request is skipped. If none can,
  the app gets a 400 that names the field.
- For a paid request of a team with a budget, an estimate is set aside until the real
  cost is saved. It's high on purpose: two bytes a token, 5,000 tokens a picture, the
  longest reply the request allows, and all of that for every paid provider it may
  reach. A request that might not fit next to the running ones gets a 429 and can try
  again. On its own it only needs something to be left, so a team can end up over its
  budget by about one request. Resume's own summaries check the budget but set nothing
  aside. Each Prism process counts its own. What couldn't be saved counts on in
  memory, until Prism restarts.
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

## Resume

For keys that turn it on, Resume handles a long chat that comes back after the
provider has dropped it from its prompt cache. The code is in
`src/prism/core/chats.py` (when), `resume.py` (where to cut, what it costs) and
`summary.py` (the summary).

```mermaid
flowchart TD
    In(["A request from a key with Resume on<br/>(emails, phone, card and ID numbers<br/>already replaced, names are not)"]) --> Known{"Seen this chat before?"}
    Known -->|no| Whole(["Send the whole chat"])
    Known -->|yes| Free{"Does a free model come first,<br/>or does the header say off?"}
    Free -->|yes| Whole
    Free -->|no| Swap["Apply the summary this chat was<br/>last sent with, if there is one"]
    Swap --> Cold{"Longer away than the<br/>provider keeps its cache?"}
    Cold -->|no| Send(["Send it unchanged"])
    Cold -->|yes| Worth{"Long, and at least 30% cheaper,<br/>summary included?"}
    Worth -->|no| Send
    Worth -->|yes| Write["Cheap model summarises the old part"]
    Write -->|"failed, or slower than the limit"| Send
    Write -->|done| Short(["Send the summary and the recent messages,<br/>and keep doing so"])
    Short -->|provider refuses it| Whole
```

- **Recognising a chat.** Apps send the whole history every time, so Prism
  fingerprints each beginning of it: team, model and every message, in order.
  Only an exact match counts. If an earlier message changes, the old summary no
  longer fits and isn't used. Another chat, or another branch, can start with the
  same messages. It only gets the summary once it has gone cold itself, and never
  one that covers what the user asked last, even if that took several messages.
- **Warm or cold.** The lifetimes are in `prices.toml` with their sources: 5
  minutes for Claude. OpenAI's older models can keep a chat for up to 24 hours,
  so Prism waits that long. It adds a minute to be safe. If a provider reports a
  cache read after a longer break, that chat gets the longer time, but only if the
  read covers most of the chat's last prompt. Any chat can keep a shared system
  prompt or shared tools cached. Such a read also renews the earlier versions of the chat, so editing the last message of a
  warm chat doesn't make it look cold. Only the provider that answered last counts,
  and only if it comes first again.
- **What is sent.** The app's system messages, one user message with the summary
  and the user's own short messages quoted, then the recent messages word for
  word. The summary is never a system message, because it's made from chat text
  and shouldn't gain the app's authority. A tool call is never separated from its
  result.
- **Keeping it stable.** The summary is stored and the same bytes are sent every
  time after that, so the provider's cache can warm up again.
- **When it goes wrong.** If the summary fails, the app's own messages are sent, or
  the earlier summary and everything after it, if the chat already had one. If
  the summary model read the chat but couldn't do it, that chat isn't tried again
  with the same model. Outages, refused requests and timeouts are tried again the
  next time it comes back cold. A summary that arrives too late is kept for
  the next time the chat goes cold. If a provider refuses the shorter chat,
  everything is sent once more. That chat isn't shortened again if the same model
  then takes all of it. An outage changes nothing: the app gets the error it would
  get without Resume, and the summary stays in use.
- **What is stored.** Fingerprints, provider, model, counts and times for each
  request, and the summary with its quotes. The summary holds chat content.
  Email addresses, phone and card numbers, IBANs, IP addresses and US ID and licence
  numbers are replaced where Prism recognises them, unless the key turned that off.
  Names, postal addresses, birth dates and health details aren't looked for, so they
  can end up in it. Both are deleted 30 days after the chat was last used, by a check
  that runs every hour. Turning Resume off or revoking the key doesn't delete them
  sooner. The request log keeps its counts and costs after that.
- **What it costs.** A summary has its own line in `request_log`, with
  `purpose = 'summary'`, and counts towards the team's budget.
- **More than one Prism process.** Two could write the same summary at the same
  time and pay for it twice. Summaries prepared ahead are planned in memory, at most
  200 at a time. A chat beyond that, or one whose plan a restart forgot, is
  summarised when it returns.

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

## Uptime and the status page

`GET /status` is public. Every minute Prism writes that minute into `heartbeats`, and
a minute without a row counts as downtime. The write goes through Postgres, which
Prism can't serve without. The figures are worked out at most once every 15 seconds,
on database connections of their own, so a crowd costs as much as one visitor. The
page holds totals only: no team, key, model, error or address. How it runs on a
server is in [`deploy/k8s`](../deploy/k8s/README.md).
