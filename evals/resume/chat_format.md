# The test chats

The 24 chats in `chats/` are made up for this test. The people, companies, places
and numbers in them are invented. They are used to measure what gets lost when
the old part of a long chat is replaced by a summary.

## One file per chat

`chats/NN-short-topic.json`:

| Field | What it holds |
|---|---|
| `id` | The file name without `.json` |
| `about` | One plain sentence |
| `system` | The app's system prompt, or `null` |
| `tools` | `null`, or a list of function tools in the OpenAI format |
| `messages` | The chat in the OpenAI format: `user`, `assistant` and `tool` messages, in order |
| `questions` | Five questions, each of a different kind |

A tool call is an assistant message with `"content": null` and `tool_calls`,
followed by one `tool` message for each call. The chat starts with a user message
and ends with an assistant message with no tool call open, so a question can be
sent as the next user message.

## A question

```json
{
  "id": "01-a",
  "kind": "fact",
  "ask": "What did the cabinet quote come to?",
  "accept": [["17,250", "17250"]],
  "reject": ["15,400"],
  "said_at": [6, 41]
}
```

- `accept` is a list of groups. An answer passes if it holds at least one string
  from every group (any letter case, whole words and numbers) and nothing from
  `reject`.
- `said_at` lists the messages that hold the answer, counting from 0.

## The kinds

| Kind | What it asks about |
|---|---|
| `fact` | An exact value given once: a name, number, date, path, ID or error code |
| `decision` | What was chosen among the options discussed, or why |
| `rule` | A preference or limit the user set early on. The question doesn't mention it, but the right answer depends on it |
| `update` | A value that was changed later. Only the current one passes, and the old one is in `reject` |
| `combine` | Two facts from different places: a sum, a comparison, who does what. A sum may not appear anywhere in the chat |
| `open` | Something left unfinished or parked |
| `never` | Something plausible that was never settled. The right answer says so. `accept` and `said_at` are empty, `reject` holds likely made-up answers, and the grader checks for "that wasn't mentioned" itself |

## Rules the chats follow

- 40 to 70 messages and 24,000 to 40,000 characters each, not counting the
  system prompt. Tool call arguments and results count.
- 8 chats use tools, some with calls made in parallel. 3 have a long pasted text
  in a user message.
- Every answer is given in the first 60% of the messages. It is not repeated in
  the last 14 messages or the last 12,000 characters. That recent part is kept
  word for word, so an answer there would test nothing.
- No answer is in the system prompt or in its own question, and none can be
  guessed without the chat.
- Values that look like the right one sit near it, so a vague summary gets it
  wrong.
- Nothing in them should be changed or refused by the gateway's own checks for
  personal data and prompt injection.
