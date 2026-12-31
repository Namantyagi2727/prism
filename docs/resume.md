# Resume after a long pause

[Back to Prism](../README.md)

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

It's off by default. Once Prism is [running](../README.md#running-it-locally), turn it on for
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
[`evals/resume`](../evals/resume/README.md).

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
