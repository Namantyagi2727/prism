# Measuring Resume

When a long chat comes back after the provider's cache has expired, Resume swaps
the old part for a summary by a cheap model. This test asks three things: what that
saves, what it gets wrong, and how long the user waits. It compares Resume with
ordinary prompt caching and with sending everything.

## Run it

You need Docker, and the project's `dev` extras.

```bash
python evals/resume/run.py                      # free, with a small local model
python evals/resume/run.py --only-local-check   # two chats, to see that it works
python evals/resume/run.py --estimate           # what a live run would cost
python evals/resume/run.py --live               # the real Claude API, costs money
python evals/resume/run.py --redo-report FILE   # mark a saved run again, no calls
python evals/resume/run.py --example            # the sums for one very long chat
```

The free run needs Ollama with `llama3.2:3b`. The live run needs
`ANTHROPIC_API_KEY` in `.env`, which only Prism reads.

A live run prints an estimate, then starts. It stops before any request that could
take the total past `--max-usd` (5 by default, 8 at most). The total comes from
Prism's own request log. Until some tokens have been counted, it expects three real
ones for every four characters, which is more than any text here should need.
`--chats 3` runs the first three chats, and `--chats 01,07`
runs those two. `--questions 1` asks one question a chat.

For one very long chat, half talk and half JSON logs, with Prism's own settings:

```bash
python evals/resume/run.py --live --chats 16- --mixed --pad-tokens 121000 --max-usd 3
```

That came to 204,000 tokens and $1.42. It needs a limit well above its cost, because
the tool stops before any request that could pass it. Without `--mixed` the filler is
denser, about 2.1 characters a token, so it costs more than `--estimate` says.

Each run saves `results/<date>-<mode>.json`, with every question, answer and cost,
and the tables next to it as Markdown.

## What happens in a run

Every request goes through a real Prism with its own database. For each of the
[24 chats](chat_format.md):

1. **No chat.** Each question is asked alone. One that's answered right this way can
   be guessed, so it's dropped from the score and listed. This doesn't apply to
   "never" questions: without the chat, "that wasn't mentioned" is simply true.
2. **Full history, ordinary caching.** The user comes back with a cold cache, then
   each question is asked.
3. **Resume.** Prism is told the chat was last used three hours ago. The user comes
   back, Prism writes the summary, then each question is asked.

Every question gets the same history and never sees another question. "Answer in one
short sentence." is added to each, in every arm.

**The return is the chat's own last user message, not a question.** Claude stores a
prompt only up to its newest message. If the first question were the return, the
history plus the second question would match nothing in the cache and be paid for in
full again. This way each arm has one cold request, and every question reads the
cache as a real next message would.

Prism's reply and its log are checked each time. The return must write to the cache
and read nothing from it. Resume must have been used, with a new summary in the log.
Later questions must read the cache. If not, the row is marked as invalid and left
out of the score. Chats where Resume wasn't used are listed with the reason, and
table B also gives the average cost with those chats counted.

## How answers are marked

By fixed rules in `grading.py`. No model judges another.

- An answer needs one accepted string from every group and no rejected one.
- Only whole words and whole numbers match. `17,250` equals `17250` and isn't in
  `117,250`. Case, accents and hyphens between words don't matter.
- A rejected value is allowed only if the sentence marks it as the old one: "not
  40", "previously 40", "raised it from 40", "60 (it was 40)", "was 40 but is now
  60". "40 or 60" fails, and so does "40 (previously 60)".
- Two different numbers with "or" between them fail, even if one is right.
- An answer that starts by saying it was never mentioned or decided fails, even if
  the right value follows. Questions about something left open are the exception.
- For something that was never mentioned, the answer has to say that first. "The fee
  is $30, not yet confirmed" fails, because it gives a fee. "I don't know" isn't
  enough. A rejected value fails it, and so does a guess such as "probably".

The rules can get an answer wrong if it's worded in an unexpected way. The report
lists the answers it can tell hold the right value but were marked wrong, so a person
can read them. It misses some. The result file holds every answer.

## The saved runs

| File in `results/` | What it is |
|---|---|
| `2026-12-23-local` | All 24 chats with the small local model. Not Claude |
| `2026-12-24-live` | The first live run, one chat, to see real token counts |
| `2026-12-24-live-2` | All 24 chats with the real Claude, $4.09 |
| `2026-12-24-live-3` | One chat of 204,000 tokens, half talk and half logs, $1.42 |

Resume was changed on 2026-12-27, after these runs. All three setups (the 24 chats
live, the long chat, and the 24 chats with the local model) were then played through
the code from before and after, with the stand-in as Claude. Every request Prism sent
was the same, byte for byte, so the runs weren't paid for again.

One more live run, of two chats full of denser filler, reached the limit after $1.32
and before it had a result.

In `live-2`, ten answers were marked wrong, five with each way of sending the chat.
Nearly all of them look right to a person. For example, 15-b names the right town and
then the fallback, and the rules count the fallback as a wrong answer. The marks were
left as they are.

The rules were corrected once after seeing results. The first full run, on
2026-12-23, showed three gaps: "January 21st", "85L" and "we didn't schedule a
date". All answers were then marked again. Five marks changed from wrong to right,
three with Resume and two with the full history.

## How to read the tables

- **A, right answers.** "Lost" is right with the full history and wrong with Resume.
  "Gained" is the reverse. The range comes from redrawing whole chats, since one bad
  summary can spoil every answer about its chat.
- Questions whose answer was still in the recent messages are counted apart. They
  say nothing about the summary.
- Resume also quotes the user's own short messages word for word. That helps
  questions the user answered, so results are split by who gave the answer. The
  report says how many of those messages were quoted.
- **B, the next message.** In a live run, two ways are measured: ordinary 5-minute
  caching and Resume, both after the cache has gone. The rest is worked out from the
  measured sizes and the price list, and each cell says which. In the free run every
  cost is an estimate, and is marked as one.
- The 1-hour cache costs
  [twice the input price](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
  to write. The table also has a 1-hour cache kept alive with a read every 55
  minutes, because that is a strong alternative after a few hours.
- **C** adds five more messages, sent soon after each other.
- **D, waiting,** runs until the whole reply is there, since these requests aren't
  streamed.

## What the numbers don't show

- **The free run isn't about Claude.** `llama3.2:3b` writes both the answers and the
  summaries. It makes things up when it summarises. Its costs are estimates, from a
  stand-in's token counts (characters / 4) at Claude's list prices, and its times are
  those of a laptop. Every table from it has "local stand-in, not Claude" in its
  title.
- **The chats are made up and have filler in them.** They're written to be tested and
  hold about 6,500 tokens each. To make them longer, exchanges about side projects
  (logs, tables, code, notes) are spread over the old part. Filler is the same every
  time and never contains an accepted or rejected answer. It's easy to tell from the
  real chat, which may make summarising easier than in a real long chat. With
  `--mixed` it's different: talk from the other 23 chats, then JSON logs.
- **The user says little in these chats**, about 600 tokens in each. A live run has
  room to quote all of it. The free run has a smaller budget for quotes and leaves
  some out, and so would a real chat with more from the user. In the filler the user
  pastes something too long to be quoted or says a few words, so it takes little of
  that budget. `--mixed` is harder: the talk from the other chats fills the budget, and
  only 6 of the user's own 17 short messages were quoted in `live-3`.
- **Most runs don't use Prism's default settings.** With the defaults, Resume starts
  to pay off at roughly 25,000 tokens. Only `live-3` uses them. These chats are shorter to fit a small budget
  or a small context, so less is kept word for word. The settings are in every
  result. With `--pad-tokens` from 25,000, the defaults are used.
- **One return per chat.** What happens after a second or third summary isn't
  measured. Neither is a summary written ahead of time.
- **One run, one model, one effort level (low).** Another run can give other answers.
- **Very long chats are hardly tested for quality.** `live-3` is one chat with five
  questions. Three of its answers were worse with Resume. 16-d and 16-e were marked
  wrong. 16-b was marked right, because it gives the right number, but it says that
  number isn't live yet, which is false.
- **Personal data checks are off** in all arms, so they can't affect the result.
