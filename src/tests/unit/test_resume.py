import json
import time
from decimal import Decimal
from typing import Any

import pytest

from prism.config import OPENAI_URL, settings
from prism.core.resume import (
    SUMMARY_OPENING,
    can_summarise,
    compare,
    find_cut,
    fingerprints,
    opening,
    prompt_cost,
    quotes,
    shorten,
    was_cached,
)
from prism.core.router import Route
from prism.core.summary import PROMPT_TOKENS, SUMMARY_TOKENS
from prism.core.tokens import count
from prism.providers.anthropic_format import to_request
from prism.providers.base import Message

OPUS = Route("anthropic", "claude-opus-5-6")
HAIKU = Route("anthropic", "claude-haiku-5-5")
FREE = Route("ollama", "llama3.2:3b")


def _say(role: str, tokens: int = 100, **more: Any) -> Message:
    return {"role": role, "content": "abc " * tokens, **more}


def _calls(*ids: str) -> Message:
    calls = [
        {"id": i, "type": "function", "function": {"name": "f", "arguments": "{}"}}
        for i in ids
    ]
    return {"role": "assistant", "content": None, "tool_calls": calls}


def _result(call_id: str, tokens: int = 100) -> Message:
    return _say("tool", tokens, tool_call_id=call_id)


SYSTEM = {"role": "system", "content": "be brief"}


def _turns(n: int) -> list[Message]:
    return [_say("user" if i % 2 == 0 else "assistant") for i in range(n)]


# --- fingerprints --------------------------------------------------------------


def test_a_grown_chat_shares_every_earlier_fingerprint() -> None:
    chat = [SYSTEM, *_turns(6)]
    before, after = fingerprints("t", "m", chat[:4]), fingerprints("t", "m", chat)
    assert len(after) == 8
    assert after[:5] == before
    assert len(set(after)) == 8
    assert all(len(f) == 64 and int(f, 16) for f in after)


def test_teams_and_models_never_share_a_fingerprint() -> None:
    starts = [("ab", "c"), ("a", "bc"), ("", "abc"), ('a","b', "c"), ("a", 'b","c')]
    found = [f for team, m in starts for f in fingerprints(team, m, _turns(2))]
    assert len(set(found)) == len(found)


def test_key_order_doesnt_matter_but_everything_else_does() -> None:
    def last(*messages: Message) -> str:
        return fingerprints("t", "m", messages)[-1]

    user = {"role": "user", "content": "café 日本 🙂"}
    assert last(user) == last(dict(reversed(user.items())))
    different = [
        last(user),
        last({**user, "name": "x"}),
        last({**user, "content": None}),
        last({**user, "content": ""}),
        last({**user, "content": [{"type": "text", "text": user["content"]}]}),
        last({"role": "user", "content": "ab"}, {"role": "user", "content": "c"}),
        last({"role": "user", "content": "a"}, {"role": "user", "content": "bc"}),
        last({"role": "user", "content": "abc"}),
    ]
    assert len(set(different)) == len(different)


def test_five_thousand_messages_are_quick() -> None:
    chat = [SYSTEM, *_turns(5_000)]
    started = time.perf_counter()
    fingerprints("t", "m", chat)
    cut = find_cut(chat, keep_tokens=20_000, scale=1.0)
    assert cut
    shorten(chat, cut, "notes")
    quotes(chat[:cut], budget_tokens=4_000, scale=1.0)
    assert can_summarise(chat[:cut])
    # Takes about 0.1 s. Going over the chat again for each message takes minutes.
    assert time.perf_counter() - started < 2


# --- where to cut --------------------------------------------------------------


@pytest.mark.parametrize(
    ("roles", "wanted"),
    [
        ([], 0),
        (["user"], 0),
        (["system", "developer", "user", "system"], 2),
        (["system"], 1),
    ],
)
def test_opening_counts_only_the_first_system_messages(
    roles: list[str], wanted: int
) -> None:
    assert opening([_say(role) for role in roles]) == wanted


def test_the_cut_keeps_as_much_as_fits() -> None:
    chat = [SYSTEM, *_turns(20), _say("user")]  # user messages at odd places
    # Four messages of 100 tokens fit, and the last three start with a user.
    assert find_cut(chat, keep_tokens=410, scale=1.0) == 19
    assert find_cut(chat, keep_tokens=310, scale=1.0) == 19
    # Real tokens are twice the rough count, so half as many fit.
    assert find_cut(chat, keep_tokens=610, scale=2.0) == 19


def test_a_long_run_of_tool_work_is_cut_inside_the_run() -> None:
    # One request, then a long job. Waiting for a user message to cut at would
    # throw away nearly all the recent work.
    job = [m for i in range(20) for m in (_calls(f"c{i}"), _result(f"c{i}"))]
    chat = [SYSTEM, _say("user"), *job, _say("assistant"), _say("user", 10)]
    cut = find_cut(chat, keep_tokens=1_000, scale=1.0)
    assert cut is not None
    assert chat[cut]["role"] == "assistant"
    assert 700 < count(chat[cut:]) <= 1_000


@pytest.mark.parametrize("keep", range(0, 1_500, 50))
def test_a_tool_call_is_never_split_from_its_results(keep: int) -> None:
    chat = [
        SYSTEM,
        _say("user"),
        _calls("a", "b", "c"),
        _result("b"),
        # Some apps put a message between the results of calls made together.
        _say("user"),
        _result("a"),
        _say("assistant"),
        _result("c"),
        _say("assistant"),
        _calls("a"),  # an id used again
        _result("a"),
        _say("user"),
    ]
    cut = find_cut(chat, keep_tokens=keep, scale=1.0)
    assert cut in (None, 2, 8, 9, 11)
    if keep in (400, 600, 800):  # what fits best starts between two results
        assert cut == 8


def test_the_last_user_message_is_always_kept() -> None:
    chat = [*_turns(6), _say("user", 5_000), _calls("a"), _result("a", 5_000)]
    assert find_cut(chat, keep_tokens=500, scale=1.0) == 6
    assert find_cut(chat, keep_tokens=0, scale=1.0) == 6


def test_no_cut_when_there_is_nothing_to_summarise() -> None:
    chat = [SYSTEM, *_turns(9)]
    assert find_cut(chat, keep_tokens=10_000, scale=1.0) is None  # it all fits
    assert find_cut([], keep_tokens=10, scale=1.0) is None
    assert find_cut([SYSTEM], keep_tokens=0, scale=1.0) is None
    assert find_cut([SYSTEM, _say("user")], keep_tokens=0, scale=1.0) is None
    assert find_cut([_say("assistant")] * 5, keep_tokens=0, scale=1.0) is None
    # Later system messages are kept anyway.
    kept = [SYSTEM, _say("system", 900), _say("user")]
    assert find_cut(kept, keep_tokens=0, scale=1.0) is None


def test_a_second_cut_comes_after_the_first() -> None:
    chat = [SYSTEM, *_turns(20), _say("user")]
    first = find_cut(chat, keep_tokens=510, scale=1.0)
    assert first == 17
    assert find_cut(chat, keep_tokens=510, scale=1.0, after=first) is None
    grown = [*chat, *_turns(11)[1:]]
    second = find_cut(grown, keep_tokens=510, scale=1.0, after=first)
    assert second == 27
    assert find_cut(chat, keep_tokens=0, scale=1.0, after=len(chat)) is None


# --- the shorter chat ----------------------------------------------------------


def test_the_shorter_chat_has_the_planned_shape() -> None:
    late = {"role": "developer", "content": "never mention prices"}
    chat = [SYSTEM, _say("user"), _say("assistant"), late, *_turns(5)]
    short = shorten(chat, 6, "the notes")
    assert short[:2] == [SYSTEM, late]
    assert short[2]["role"] == "user"  # never the app's own voice
    assert short[2]["content"].startswith(SUMMARY_OPENING)
    assert "the notes" in short[2]["content"]
    assert [id(m) for m in short[3:]] == [id(m) for m in chat[6:]]


def test_the_shorter_chat_stays_the_same_as_the_chat_grows() -> None:
    chat = [SYSTEM, *_turns(7)]
    grown = [*chat, _say("system"), *_turns(4)]
    one = json.dumps(shorten(chat, 5, "日本 notes"))
    assert json.dumps(shorten(chat, 5, "日本 notes")) == one
    assert json.dumps(shorten(grown, 5, "日本 notes")).startswith(one[:-1])


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-haiku-4-5"])
def test_claude_takes_the_shorter_chat(model: str) -> None:
    # Haiku 4.5 takes system messages only at the start.
    chat = [SYSTEM, _say("user"), _say("system"), _calls("a"), _result("a")]
    chat += [_say("assistant"), _say("user")]
    for cut in (5, 6):
        body, _ = to_request(shorten(chat, cut, "notes"), model, {})
        assert [m["role"] for m in body["messages"]][0] == "user"
        assert len(body["system"]) == 2


# --- the user's own words ------------------------------------------------------


def _user(text: Any) -> Message:
    return {"role": "user", "content": text}


def test_quotes_keep_the_users_words_and_nobody_elses() -> None:
    summary = shorten([_say("user"), _say("user")], 1, "old notes")[0]
    text = quotes(
        [
            SYSTEM,
            summary,
            _user("never  use *tabs*\n  ok?"),
            {"role": "assistant", "content": "I suggest tabs"},
            _user(
                [{"type": "text", "text": "日本 first"}, {"type": "text", "text": "x"}]
            ),
            _user("pasted " * 300),
            _user(""),
            _user(None),
            _user("ship it"),
        ],
        budget_tokens=1_000,
        scale=1.0,
    )
    assert "never  use *tabs*\n  ok?" in text
    assert text.index("tabs") < text.index("日本 first\nx") < text.index("ship it")
    for left_out in ("suggest", "pasted", "old notes", "be brief", "None"):
        assert left_out not in text


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_quotes_keep_the_newest_within_the_budget(scale: float) -> None:
    chat = [_user(f"ask {i:04}") for i in range(1_000)]
    text = quotes(chat, budget_tokens=500, scale=scale)
    assert 400 < count([_user(text)]) * scale <= 500
    kept = [i for i in range(1_000) if f"ask {i:04}" in text]
    assert kept == list(range(kept[0], 1_000))


def test_no_quotes_is_an_empty_string() -> None:
    assert quotes([], budget_tokens=100, scale=1.0) == ""
    assert quotes([_say("assistant")], budget_tokens=100, scale=1.0) == ""
    assert quotes([_user("hello there")], budget_tokens=0, scale=1.0) == ""


# --- what can be summarised ----------------------------------------------------


def test_text_and_tool_calls_can_be_summarised() -> None:
    refusal = {"type": "refusal", "refusal": "no"}
    chat = [
        SYSTEM,
        _user([{"type": "text", "text": "hi"}]),
        _calls("a", "b"),
        _result("a"),
        {
            "role": "tool",
            "tool_call_id": "b",
            "content": [{"type": "text", "text": ""}],
        },
        {"role": "assistant", "content": [refusal]},
        {"role": "assistant", "content": None, "refusal": "no", "audio": None},
        {"role": "assistant", "content": "x", "reasoning_content": "thinking"},
    ]
    assert can_summarise(chat)
    assert can_summarise([])


@pytest.mark.parametrize(
    "message",
    [
        _user(
            [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {}}]
        ),
        _user([{"type": "file", "file": {"file_id": "f"}}]),
        _user([{"type": "input_audio", "input_audio": {}}]),
        _user([{"type": "text"}]),
        _user(["loose text"]),
        _user({"type": "text", "text": "hi"}),
        {"role": "assistant", "content": None, "audio": {"id": "a"}},
        {"role": "user", "content": "look", "images": ["aGk="]},
        {"role": "function", "name": "f", "content": "1"},
    ],
)
def test_anything_else_cant(message: Message) -> None:
    assert not can_summarise([SYSTEM, message])


# --- is it worth it ------------------------------------------------------------


def test_a_prompt_costs_the_write_price_except_what_was_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openai_base_url", OPENAI_URL)
    assert prompt_cost(OPUS, 100_000) == Decimal("0.5")
    assert prompt_cost(OPUS, 100_000, cached=100_000) == Decimal("0.02")
    assert prompt_cost(OPUS, 100_000, cached=50_000) == Decimal("0.26")
    assert prompt_cost(Route("openai", "gpt-4o"), 100_000) == Decimal("0.25")
    assert prompt_cost(FREE, 100_000) == 0
    assert prompt_cost(Route("anthropic", "claude-imaginary-9"), 100) is None


def test_both_ways_are_priced_with_the_summary_included(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("prism.core.resume.piece_room", lambda chunk: 90_000)
    choice = compare(
        OPUS,
        HAIKU,
        full_tokens=200_000,
        old_tokens=180_000,
        chunk_tokens=120_000,
        quote_tokens=2_000,
    )
    # Two parts of 90,000 read at $0.125 and the notes written at $0.50, then
    # 20,000 recent tokens, the notes and the quotes written to Opus's cache at $5.
    summary = 2 * (90_000 + PROMPT_TOKENS) * Decimal("0.125")
    summary += SUMMARY_TOKENS * Decimal("0.50")
    rest = (20_000 + SUMMARY_TOKENS + 2_000) * Decimal(5)
    assert choice.full == Decimal(1)
    assert choice.short == (summary + rest) / 1_000_000
    assert choice.worth_it


def test_parts_stay_below_the_price_step_and_one_big_part_doesnt() -> None:
    def short(chunk: int) -> Decimal:
        choice = compare(
            OPUS, HAIKU, full_tokens=400_000, old_tokens=390_000, chunk_tokens=chunk
        )
        assert choice.short is not None
        return choice.short

    # Reading 390,000 tokens at $0.125 or, above the step, at $0.625.
    assert short(500_000) - short(90_000) > Decimal("0.19")


def test_an_answering_model_with_a_price_step_gains_from_getting_under_it() -> None:
    sizes = {"full_tokens": 150_000, "old_tokens": 130_000, "chunk_tokens": 90_000}
    choice = compare(HAIKU, HAIKU, **sizes)
    assert choice.full == Decimal("0.09375")  # 150,000 at $0.625
    assert choice.worth_it


@pytest.mark.parametrize(("old", "worth_it"), [(10_000, False), (90_000, True)])
def test_it_has_to_save_thirty_percent(old: int, worth_it: bool) -> None:
    choice = compare(
        OPUS, HAIKU, full_tokens=100_000, old_tokens=old, chunk_tokens=90_000
    )
    assert choice.full is not None and choice.short is not None
    assert (choice.short <= choice.full * Decimal("0.7")) is worth_it
    assert choice.worth_it is worth_it


@pytest.mark.parametrize(
    ("route", "summary_route", "known"),
    [
        (FREE, FREE, (True, True)),
        (FREE, HAIKU, (True, True)),
        (Route("anthropic", "claude-imaginary-9"), HAIKU, (False, False)),
        (OPUS, Route("anthropic", "claude-imaginary-9"), (True, False)),
    ],
)
def test_never_worth_it_when_free_or_unknown(
    route: Route, summary_route: Route, known: tuple[bool, bool]
) -> None:
    sizes = {"full_tokens": 400_000, "old_tokens": 390_000, "chunk_tokens": 90_000}
    choice = compare(route, summary_route, **sizes)
    assert not choice.worth_it
    assert (choice.full is not None, choice.short is not None) == known


# --- was it really this chat in the cache --------------------------------------


@pytest.mark.parametrize(
    ("own", "read", "cached"),
    [
        (10_000, 18_000, True),  # all of the last prompt
        (10_000, 17_900, True),  # OpenAI rounds down
        (10_000, 40_000, True),  # a pasted file since then, sent twice
        (10_000, 0, False),
        (10_000, 8_000, False),  # only the opening
        (10_000, 12_000, False),  # the opening, half as big again as estimated
        (10_000, 13_000, False),  # and examples that other chats start with
        (100, 8_100, False),  # too little of its own to tell
        (2_000, 10_000, False),
        (5_000, 13_000, True),
    ],
)
@pytest.mark.parametrize("scale", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("in_tools", [False, True])
def test_a_cache_read_has_to_reach_the_chats_own_messages(
    own: int, read: int, cached: bool, scale: float, in_tools: bool
) -> None:
    before = [_say("system", 8_000), _say("user", own)]
    params: dict[str, Any] = {}
    if in_tools:
        before[0] = SYSTEM
        params["tools"] = ["abc " * 8_000]
    found = was_cached(before, params, read=round(read * scale), scale=scale)
    assert found is cached


def test_an_earlier_summary_counts_as_the_chats_own() -> None:
    chat = shorten([SYSTEM, *_turns(20)], 11, "abc " * 5_000)
    whole = count(chat)
    assert was_cached(chat, {}, read=whole, scale=1)
    assert not was_cached(chat, {}, read=count(chat[:1]), scale=1)


def test_reading_nothing_is_never_a_cached_chat() -> None:
    tiny = [{"role": "user", "content": "?"}]  # rounds down to no tokens at all
    assert not was_cached(tiny, {}, read=0, scale=1)
