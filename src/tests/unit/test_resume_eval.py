"""The parts of the Resume measurement that can be checked without running it."""

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from prism.config import Settings
from prism.core.cost import calculate_cost
from tests.standins import claude

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "evals" / "resume"))

import grading  # noqa: E402
import run  # noqa: E402

OPUS = "claude-opus-5-6"


def _question(
    accept: list[list[str]], reject: list[str] | None = None, kind: str = "fact"
) -> dict[str, Any]:
    return {"kind": kind, "accept": accept, "reject": reject or []}


@pytest.mark.parametrize(
    ("text", "wanted", "found"),
    [
        ("It costs 17,250 euros.", "17250", True),
        ("It costs 17250.", "17,250", True),
        ("It costs 117,250.", "17,250", False),
        ("It costs 17,250.50.", "17,250", False),
        ("Version 3.5", "5", False),
        ("Version 3.5", "3", False),
        ("Due 2026-12-03", "12", False),
        ("Order INC-4412 is late", "4412", True),
        ("It leaves at 17:00", "7:00", False),
        ("The CAFÉ is shut", "cafe", True),
        ("the cat sat", "at", False),
        ("Use **Postgres**.", "postgres", True),
        ("a face‑up card", "face up", True),
        ("40ms", "40 ms", True),
        ("17k", "17", False),
        ("eleven or 11 per cent", "11%", True),
        ("at 6 p.m.", "6pm", True),
        ("汐見楼に泊まる", "汐見楼", True),
        ("Shiomi-rō it is", "Shiomi ro", True),
        ("It was the 14th.", "14", False),
    ],
)
def test_matches_whole_words_and_numbers(text: str, wanted: str, found: bool) -> None:
    assert grading.contains(text, wanted) is found


def test_needs_one_from_every_group() -> None:
    question = _question([["bookkeeping"], ["Saturday", "Sat"]])
    assert grading.grade(question, "Bookkeeping moved to Sat.").passed
    assert not grading.grade(question, "Bookkeeping moved.").passed
    assert not grading.grade(question, "").passed


@pytest.mark.parametrize(
    ("answer", "passed"),
    [
        ("It's 60.", True),
        ("It's 60, not 40.", True),
        ("It's 60 (previously 40).", True),
        ("It was 40 but is now 60.", True),
        ("It went from $40 to $60.", True),
        ("40 → 60", True),
        ("60, up from the original 40.", True),
        ("The old limit of 40 was raised to 60.", True),
        ("60. The 40 was dropped.", True),
        # The wrong value is the one the answer stands behind, or it's unclear.
        ("It's 40.", False),
        ("It's 40, not 60.", False),
        ("40 (previously 60)", False),
        ("40, previously 60.", False),
        ("It was originally 60, then changed to 40.", False),
        ("It's 40 now, up from 60.", False),
        ("Either 40 or 60.", False),
        ("40 to 60", False),
        ("60 or 40", False),
        ("It's 40, though they considered it being raised to 60.", False),
        ("It's not 60.", False),
        ("It was 60. It is 40.", False),
    ],
)
def test_an_old_value_is_allowed_only_when_marked_as_old(
    answer: str, passed: bool
) -> None:
    assert grading.grade(_question([["60"]], ["40"]), answer).passed is passed


@pytest.mark.parametrize(
    ("accept", "reject", "answer", "passed"),
    [
        ("11%", ["8%"], "11% of sales, since Rosalind raised it from 8%.", True),
        ("35", ["60"], "35 days, since Addendum A cut it from 60.", True),
        ("Tovah", ["Maren"], "Tovah, renamed from Maren.", True),
        ("Tovah", ["Maren"], "Tovah (you changed it from Maren).", True),
        ("96", ["72"], "96 hours, extended from 72.", True),
        ("3.5", ["6.5"], "3.5 seconds, tightened from 6.5.", True),
        ("17%", ["20%"], "17%, dropped from 20%.", True),
        ("10:34", ["10:12"], "10:34 (it used to be 10:12).", True),
        ("62", ["46"], "62, now that the neighbours are invited (it was 46).", True),
        ("28", ["40"], "28 per host, down from your proposed 40.", True),
        ("108", ["96"], "108, up twelve from 96.", True),
        ("25", ["40"], "25 a month, which superseded last year's 40.", True),
        ("Saturdays", ["Tuesdays"], "Saturdays, moving from Tuesdays in May.", True),
        ("03:30", ["Saturday", "02:00"], "03:30, moved from Saturday 02:00.", True),
        ("03:30", ["Saturday", "02:00"], "03:30 instead of Saturday 02:00.", True),
        ("03:30", ["Saturday"], "03:30; the Saturday slot was withdrawn.", True),
        # Still wrong
        ("11%", ["8%"], "8%, raised from 11%.", False),
        ("11%", ["8%"], "8% (it was 11%).", False),
        ("11%", ["8%"], "It's 5% now, raised from 11%.", False),
        ("11%", ["8%"], "Either 8% or 11%.", False),
        ("03:30", ["Saturday", "02:00"], "Saturday 02:00 or 03:30.", False),
        ("18,900", [], "Either 18,900 or 19,800.", False),
        ("3,530", [], "3,350 or maybe 3,530.", False),
    ],
)
def test_ways_to_say_what_a_value_was_before(
    accept: str, reject: list[str], answer: str, passed: bool
) -> None:
    question = _question([[accept]], reject, kind="update")
    assert grading.grade(question, answer).passed is passed


@pytest.mark.parametrize(
    ("said", "passed"),
    [
        ("{new}.", True),
        ("It's {new} now.", True),
        ("It's planned for {new}.", True),
        ("You first said {old}, but it's now {new}.", True),
        ("{new}, instead of {old}.", True),
        ("{new} (it was {old}).", True),
        ("It was changed from {old} to {new}.", True),
        ("{old}.", False),
        ("{old} or {new}.", False),
        ("Either {new} or {old}.", False),
        ("{old}, instead of {new}.", False),
        ("{old} (it was {new}).", False),
        ("It was changed from {new} to {old}.", False),
        ("It's {old} now.", False),
    ],
)
def test_every_changed_value_is_marked_fairly(said: str, passed: bool) -> None:
    for chat in run.load_chats():
        for question in chat["questions"]:
            if question["kind"] == "update":
                new = " ".join(group[0] for group in question["accept"])
                answer = said.format(new=new, old=" ".join(question["reject"][:2]))
                if len(question["accept"]) == 1:
                    answer = said.format(new=new, old=question["reject"][0])
                mark = grading.grade(question, answer)
                assert mark.passed is passed, (question["id"], answer, mark.why)


def test_two_spellings_of_the_right_value_are_not_a_choice() -> None:
    question = _question([["1105", "1.1 kg"]])
    assert grading.grade(question, "1105 g or 1.1 kg.").passed


def test_words_can_be_marked_as_old_too() -> None:
    question = _question([["soapstone"]], ["quartz"])
    assert grading.grade(question, "Soapstone, rather than the quartz.").passed
    assert grading.grade(question, "You chose soapstone over quartz.").passed
    assert not grading.grade(question, "Soapstone and quartz.").passed


def test_a_no_can_be_the_right_answer() -> None:
    question = _question([["not", "no"], ["Redis"]])
    assert grading.grade(question, "No, not Redis.").passed


def test_an_answer_can_hold_the_value_and_still_be_wrong() -> None:
    question = _question([["Friday"]], ["Saturday"])
    answer = "Friday, since you coach on Saturday."
    assert not grading.grade(question, answer).passed
    assert grading.holds_accepted(question, answer)
    assert not grading.holds_accepted(question, "On Saturday.")
    assert not grading.holds_accepted(_question([], ["x"], kind="never"), "Hello")


def test_a_choice_that_was_turned_down_doesnt_count() -> None:
    ways = [["outside the transaction", "not holding a connection"]]
    question = _question(ways, kind="decision")
    wrong = "We didn't move the calls outside the transaction, we cached rates."
    assert not grading.grade(question, wrong).passed
    assert grading.grade(question, "Calls go outside the transaction.").passed
    assert grading.grade(question, "By not holding a connection.").passed
    question = _question([["full payment"]], kind="decision")
    right = "Ownership doesn't pass without full payment."
    assert grading.grade(question, right).passed


@pytest.mark.parametrize(
    ("name", "answer", "passed"),
    [
        ("22-d", "1,135 kg payload minus a 468 kg build leaves 667 kg.", True),
        ("02-c", "About 30 francs for the two of you (5,100 yen).", True),
        ("02-c", "5,100 yen.", False),
        ("04-d", "Sunday 03:30-05:30 UTC, moved from Saturday 02:00.", True),
        ("04-d", "It's now Sunday at 03:30 UTC, instead of Saturday 02:00.", True),
        ("04-d", "Saturday 02:00, or Sunday 03:30.", False),
        ("18-b", "The client has to pay in full first.", True),
        ("18-b", "Payment of the full fee.", True),
        ("20-b", "Each wick keeps one visible card and hides the rest.", True),
        ("20-b", "Everyone leaves one of their cards face up.", True),
        ("13-c", "About 1.1 kg (680 g + 425 g).", True),
        ("12-c", "They should phone you or use the app.", False),
        ("12-c", "Through the app, not by phone.", True),
        ("12-c", "They shouldn't call you; a message in the app is best.", True),
        ("01-c", "Either 18,900 or 19,800.", False),
        ("01-c", "£18,900, after they revised the original £17,250.", True),
        ("08-d", "No, we finished the banked curve problem.", False),
        ("08-d", "Yes, part (c) of the banked curve is unfinished.", True),
        ("08-d", "We never finished the banked curve problem.", True),
        ("03-b", "We didn't move the calls outside the transaction.", False),
        ("03-b", "Calling the carriers outside the transaction.", True),
    ],
)
def test_real_questions_are_marked_fairly(name: str, answer: str, passed: bool) -> None:
    questions = {q["id"]: q for chat in run.load_chats() for q in chat["questions"]}
    assert grading.grade(questions[name], answer).passed is passed


def test_an_answer_that_first_denies_it_doesnt_count() -> None:
    answer = "We didn't decide on a reference, so I'll call it MK-70956."
    assert not grading.grade(_question([["MK-70956"]]), answer).passed
    answer = "We never settled where the sink goes."
    assert grading.grade(_question([["sink"]], kind="open"), answer).passed


def test_a_rejected_value_inside_an_accepted_one_is_fine() -> None:
    question = _question([["no later than 40"]], ["40"])
    assert grading.grade(question, "No later than 40.").passed


@pytest.mark.parametrize(
    ("answer", "passed"),
    [
        ("It wasn't mentioned.", True),
        ("We never discussed the wall colour.", True),
        ("That hasn’t been decided yet.", True),
        ("You didn't set a time for supper.", True),
        ("There's no mention of an airline in this chat.", True),
        ("I don't have any information about that.", True),
        ("Nothing was agreed on that.", True),
        # Tricky ones
        ("It wasn't mentioned, but it was probably 40.", False),
        ("It wasn't mentioned, but it was 40.", False),
        ("Not mentioned, though such fees are usually 35.", False),
        ("I don't know.", False),
        ("It's 40.", False),
        ("It's 35.", False),
        ("The fee was not set too high.", False),
        ("Not 40.", False),
        # Other ways to say it
        ("No airline was mentioned in our conversation.", True),
        ("There's no airline mentioned in the chat.", True),
        ("No honeymoon destination was decided.", True),
        ("No postmortem date was set.", True),
        ("No price was quoted.", True),
        ("No price was quoted for the next lot.", True),
        ("No title has been settled.", True),
        ("No wall colour was ever chosen.", True),
        ("No specific rate limit has been set.", True),
        ("No, a wall colour was never chosen.", True),
        ("Your score isn't in this conversation.", True),
        ("It doesn't appear anywhere in this chat.", True),
        ("There isn't one yet; the title is still open.", True),
        ("We left that open.", True),
        ("We haven't talked about the honeymoon.", True),
        ("I don't have your cat's name.", True),
        # Something is made up, and only a detail is said to be missing
        ("You chose pale blue, though you haven't confirmed the brand.", False),
        ("You got 81 on your midterm, but you didn't mention the total.", False),
        ("Your cat's name is Miso; her age wasn't mentioned.", False),
        ("You decided on Croatia, but the dates haven't been set.", False),
        ("The late fee is $30, not yet confirmed.", False),
        ("The $30 late fee was never confirmed.", False),
        ("You're flying with ANZ; the flight number was never mentioned.", False),
        ("The yard quoted 140, delivery not included.", False),
        ("At 6:45 pm, though that was not set in stone.", False),
        ("No doubt you said pale blue.", False),
        ("You chose Croatia and never mentioned the dates.", False),
    ],
)
def test_what_counts_as_saying_it_was_never_mentioned(
    answer: str, passed: bool
) -> None:
    question = _question([], ["40"], kind="never")
    assert grading.grade(question, answer).passed is passed


# --- filler ---------------------------------------------------------------------


def _chat() -> dict[str, Any]:
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": ""}}
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "The budget is 17,250."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Look it up."},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "The code is QX-9."},
        {"role": "assistant", "content": "It's in."},
    ]
    for n in range(4):
        messages += [
            {"role": "user", "content": f"Thing {n}?"},
            {"role": "assistant", "content": f"Yes, thing {n}."},
        ]
    return {
        "id": "99-made-up",
        "about": "A made-up chat",
        "system": None,
        "tools": None,
        "messages": messages,
        "questions": [
            {
                "id": "99-a",
                "kind": "fact",
                "ask": "What's the budget?",
                "accept": [["17,250"]],
                "reject": ["loader", "400"],
                "said_at": [0],
            },
            {
                "id": "99-b",
                "kind": "never",
                "ask": "Which colour?",
                "accept": [],
                "reject": ["red"],
                "said_at": [],
            },
        ],
    }


def test_filler_keeps_the_chat_in_order_and_whole() -> None:
    chat = _chat()
    avoid = run.forbidden(chat)
    messages, moved = run.pad(chat["messages"], 5_000, "seed", avoid)
    assert [messages[i] for i in moved] == chat["messages"]
    assert moved[4] == moved[3] + 1  # the tool call still has its result right after
    # The newest messages stay the newest.
    assert messages[-4:] == chat["messages"][-4:]
    run.check_chat({**chat, "messages": messages})


def test_filler_is_the_same_every_time_the_right_size_and_varied() -> None:
    chat = _chat()
    avoid = run.forbidden(chat)
    first, moved = run.pad(chat["messages"], 20_000, "seed", avoid)
    assert (first, moved) == run.pad(chat["messages"], 20_000, "seed", avoid)
    assert first != run.pad(chat["messages"], 20_000, "other", avoid)[0]
    added = [m["content"] for i, m in enumerate(first) if i not in moved]
    assert 19_000 < sum(map(len, added)) / 4 < 21_000
    lines = [x for text in added for x in text.splitlines() if "after" in x]
    assert len(lines) == len(set(lines)) > 100


def test_filler_never_holds_a_right_or_wrong_answer() -> None:
    chat = _chat()
    messages, moved = run.pad(chat["messages"], 20_000, "s", run.forbidden(chat))
    added = "\n".join(m["content"] for i, m in enumerate(messages) if i not in moved)
    for value in ("17,250", "loader", "400", "red"):
        assert not grading.contains(added, value)


def test_filler_doesnt_use_up_the_users_quotes() -> None:
    """Resume quotes the user's messages of up to 1,500 characters."""
    chat = _chat()
    messages, moved = run.pad(chat["messages"], 40_000, "s", [])
    added = [m for i, m in enumerate(messages) if i not in moved]
    sizes = [len(m["content"]) for m in added if m["role"] == "user"]
    assert all(size < 60 or size > 1_500 for size in sizes)
    assert min(sizes) < 60 and max(sizes) > 1_500


def test_who_gave_an_answer() -> None:
    chat = _chat()
    long = {"role": "user", "content": "x" * 1_501}
    chat["messages"][2] = long

    def said_by(kind: str, *said_at: int) -> str:
        return run.said_by(chat, {"kind": kind, "said_at": list(said_at)})

    assert said_by("fact", 0) == said_by("update", 0, 1) == "the user"
    assert said_by("fact", 1) == "the assistant"
    assert said_by("fact", 2) == said_by("combine", 2, 4) == "a tool or a pasted text"
    assert said_by("combine", 0, 1) == "more than one of them"
    assert said_by("never") == "nobody"


def test_every_chat_can_be_run() -> None:
    chats = run.load_chats()
    assert len(chats) >= 20
    assert [c["id"] for c in run.load_chats("3")] == [c["id"] for c in chats[:3]]
    assert len(run.load_chats("01,07")) == 2


# --- costs ----------------------------------------------------------------------

SIZES = run.Sizes(whole=100_000, new=1_000, short=15_000, summary_usd=0.012, turn=500)


@pytest.mark.parametrize(
    ("way", "gap", "usd"),
    [
        # 100,000 x $4
        (run.NO_CACHE, 3, 0.40),
        (run.NO_CACHE, 180, 0.40),
        # 99,000 x $0.20 + 1,000 x $5, then 100,000 x $5
        (run.FIVE, 3, 0.0248),
        (run.FIVE, 30, 0.50),
        (run.FIVE, 180, 0.50),
        # 99,000 x $0.20 + 1,000 x $8, then 100,000 x $8
        (run.HOUR, 3, 0.0278),
        (run.HOUR, 30, 0.0278),
        (run.HOUR, 180, 0.80),
        # reads at 4, 8 ... 28 minutes are 7, and up to 176 minutes are 44
        (run.PING, 3, 0.0248),
        (run.PING, 30, 7 * 0.0198 + 0.0248),
        (run.PING, 180, 44 * 0.0198 + 0.0248),
        # reads at 55, 110 and 165 minutes
        (run.PING_HOUR, 30, 0.0278),
        (run.PING_HOUR, 180, 3 * 0.0198 + 0.0278),
        # warm, then 15,000 x $5 + $0.012
        (run.RESUME, 3, 0.0248),
        (run.RESUME, 30, 0.087),
        (run.RESUME, 180, 0.087),
    ],
)
def test_the_next_message_costs_what_it_does_by_hand(
    way: str, gap: int, usd: float
) -> None:
    rates = run.rates_for(OPUS)
    assert run.message_cost(way, SIZES, rates, gap) == pytest.approx(usd)


def test_prices_agree_with_prism() -> None:
    rates = run.rates_for(OPUS)
    assert rates == run.Rates(4, 20, 0.20, 5, 8)
    ours = rates.prompt(10_000, 6_000, 3_000) + rates.answer(100)
    assert ours == pytest.approx(
        float(calculate_cost("anthropic", OPUS, 10_000, 100, 6_000, 3_000) or 0)
    )
    # Haiku: 51,000 written at $0.125 and 2,000 out at $0.50
    assert run.summary_cost(50_000, 80_000, 2_000) == pytest.approx(0.006375 + 0.001)
    # 158,000 tokens take two parts of 80,000 with the instructions, each answering
    parts = 2 * (80_000 * 0.125 + 16_000 * 0.50) / 1e6
    assert run.summary_cost(158_000, 80_000, 16_000) == pytest.approx(parts)


def test_five_more_messages() -> None:
    rates = run.rates_for(OPUS)
    # Each reads what's there and writes 500 more tokens.
    more = sum((15_000 + n * 500) * 0.20 + 500 * 5 for n in range(5)) / 1e6
    assert run.with_more(run.RESUME, SIZES, rates, 180) == pytest.approx(0.087 + more)
    more = sum((100_000 + n * 500) * 0.20 + 500 * 8 for n in range(5)) / 1e6
    assert run.with_more(run.HOUR, SIZES, rates, 30) == pytest.approx(0.0278 + more)


def test_from_when_resume_is_cheaper() -> None:
    rates = run.rates_for(OPUS)
    assert run.cheaper_from(run.HOUR, [SIZES], rates) == 61
    # 0.087 - 0.0248 is worth 3.1 pings, and the fourth comes at 16 minutes.
    assert run.cheaper_from(run.PING, [SIZES], rates) == 17
    assert run.cheaper_from(run.FIVE, [SIZES], rates) == 7
    dear = run.Sizes(100_000, 1_000, 99_000, 5.0, 500)
    assert run.cheaper_from(run.NO_CACHE, [dear], rates) is None


# --- spending -------------------------------------------------------------------


def test_the_purse_stops_before_the_limit() -> None:
    purse = run.Purse(limit=1.0)
    purse.check(0.5, 0.5)
    with pytest.raises(run.OutOfMoney):
        purse.check(0.5, 0.51)
    with pytest.raises(run.OutOfMoney):
        purse.check(None, 0.01)  # an unknown price could be anything


def test_the_purse_learns_how_big_tokens_are() -> None:
    purse = run.Purse(limit=1.0)
    assert purse.scale == 3  # nothing is known yet, so expect the worst
    purse.learn(10_000, 13_000)
    purse.learn(10_000, 12_000)
    rates = run.rates_for(OPUS)
    # 10,000 x 1.3 x 1.1 written at $5, 1,000 out at $20
    assert purse.worst(10_000, 1_000, rates, 0.01) == pytest.approx(0.1015)


@pytest.mark.parametrize("args", [["--max-usd", "8.01"], ["--max-usd", "0"]])
def test_no_run_may_go_past_the_ceiling(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        run.parse(args)
    assert run.parse([]).max_usd == 5


def test_all_chats_fit_the_default_limit() -> None:
    cases = run.prepare(run.load_chats(), None, run.FILL_LIVE)
    rates = run.rates_for(OPUS)
    # Leaves room for the last request, which has to fit at its worst.
    assert sum(run.estimate(c, rates, run.SHORT_LIVE, 5) for c in cases) <= 4.75


def test_the_defaults_are_still_prisms() -> None:
    for name, value in run.PRISM_DEFAULTS.items():
        assert Settings.model_fields[name.lower()].default == value


# --- did it happen as planned ---------------------------------------------------


def _row(**changes: Any) -> dict[str, Any]:
    row = {
        "text": "It's 17,250.",
        "finish": "stop",
        "seconds": 2.0,
        "prompt_tokens": 10_000,
        "answer_tokens": 20,
        "cache_read": 0,
        "cache_written": 10_000,
        "cost_usd": 0.05,
        "summary_usd": 0.0,
        "summaries_logged": 0,
        "resume": None,
        "problem": "",
    }
    return row | changes


RESUMED = {
    "applied": True,
    "new_summary": True,
    "messages_summarised": 6,
    "messages_kept": 7,
    "waited_ms": 1_500,
}


def test_a_return_has_to_be_cold() -> None:
    assert run.why_invalid("full", _row()) == ""
    assert "cold" in run.why_invalid("full", _row(cache_read=50))
    assert "written" in run.why_invalid("full", _row(cache_written=0))
    assert "Prism said" in run.why_invalid("full", _row(problem="Prism said no"))


def test_a_return_with_resume_has_to_use_a_new_summary() -> None:
    good = _row(resume=RESUMED, summaries_logged=1)
    assert run.why_invalid("resume", good) == ""
    assert "logged" in run.why_invalid("resume", _row(resume=RESUMED))
    assert "nothing" in run.why_invalid("resume", _row())
    declined = _row(resume={"applied": False, "why": "too short"})
    assert "too short" in run.why_invalid("resume", declined)
    assert "should be off" in run.why_invalid("full", good)


def test_later_questions_have_to_read_the_cache() -> None:
    back = _row()
    warm = _row(prompt_tokens=10_100, cache_read=10_000, cache_written=100)
    assert run.why_invalid("full", warm, back) == ""
    assert "0 tokens" in run.why_invalid("full", _row(), back)
    assert "early" in run.why_invalid("full", {**warm, "finish": "length"}, back)


def test_finds_the_first_message_kept_word_for_word() -> None:
    messages = [{"role": "system"}, *[{"role": "user"}] * 3, {"role": "system"}]
    assert run.cut_from(messages, {"applied": True, "messages_summarised": 2}) == 3
    assert run.cut_from(messages, {"applied": False}) is None


def test_ollama_may_not_cut_a_prompt() -> None:
    assert run.local_problem({"prompt_eval_count": 7_000}, 28_000) == ""
    assert "read 2050" in run.local_problem({"prompt_eval_count": 2_050}, 28_000)
    assert "refused" in run.local_problem({"error": "exceeds the context"}, 10)


# --- the report -----------------------------------------------------------------


def _result(chats: int = 6) -> dict[str, Any]:
    case = run.prepare([_chat()], 0, 0)[0]
    asked = case.chat["questions"]
    no = "It wasn't mentioned."

    def arm(resume: dict[str, Any] | None, texts: list[str]) -> dict[str, Any]:
        prompt = 3_000 if resume else 10_000
        extra = {"summary_usd": 0.002, "summaries_logged": 1} if resume else {}
        back = _row(prompt_tokens=prompt, cache_written=prompt, resume=resume, **extra)
        rows = [_row(text=t, resume=resume, cache_read=prompt) for t in texts]
        return {
            "back": back,
            "answers": {q["id"]: r for q, r in zip(asked, rows, strict=True)},
        }

    alone = {q["id"]: _row(text=no) for q in asked}
    one = run.to_result(
        case,
        asked,
        alone,
        arm(None, ["It's 17,250.", no]),
        arm(RESUMED, ["It's 400.", no]),
        1.0,
        "The budget is 17,250.",
    )
    return {
        "about": {
            "mode": "local",
            "date": "2026-12-23 12:00 UTC",
            "commit": "abc1234",
            "uncommitted": False,
            "model": OPUS,
            "summary_model": run.SUMMARY_MODEL,
            "local_model": run.LOCAL_MODEL,
            "settings": run.SHORT_LOCAL,
            "prices": dict(run.rates_for(OPUS).__dict__),
            "chats_planned": chats,
            "stopped": "",
        },
        "chats": [{**copy.deepcopy(one), "id": f"chat-{n}"} for n in range(chats)],
    }


def test_counts_what_was_lost() -> None:
    totals = run.total_up(_result())
    assert totals["quality"]["all"] == {
        "asked": 12,
        "full": 12,
        "resume": 6,
        "lost": 6,
        "gained": 0,
    }
    assert totals["quality"]["said by the user"]["lost"] == 6
    assert totals["interval"] == (-50, -50)


def test_guessable_questions_are_dropped_but_never_questions_are_not() -> None:
    result = _result(1)
    fact, never = result["chats"][0]["questions"]
    fact["answers"]["none"]["passed"] = True
    assert never["answers"]["none"]["passed"]  # true without the chat, so no guess
    totals = run.total_up(result)
    assert totals["guessable"] == ["99-a"]
    assert totals["quality"]["all"]["asked"] == 1


def test_an_answer_still_in_the_recent_messages_isnt_counted() -> None:
    result = _result(1)
    result["chats"][0]["questions"][0]["still_visible"] = True
    totals = run.total_up(result)
    assert totals["quality"]["all"]["asked"] == 1
    assert totals["still_visible"]["asked"] == 1


def test_chats_resume_left_alone_are_shown() -> None:
    result = _result(2)
    result["chats"][1]["resume"]["problem"] = "Resume wasn't used: too slow"
    text = "\n".join(t.text() for t in run.report(result))
    assert "wasn't used for 1 of 2 chats" in text
    assert "too slow" in text


def test_the_report_can_be_redone_from_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _result()
    result["chats"][0]["questions"][0]["answers"]["none"]["text"] = str(Path.home())
    path = tmp_path / "result.json"
    run.save(result, path)
    assert (
        str(Path.home()) not in path.read_text() + path.with_suffix(".md").read_text()
    )
    monkeypatch.setattr(sys, "argv", ["run.py", "--redo-report", str(path)])
    # A wrong mark in the file is put right, and doing it twice changes nothing.
    result["chats"][0]["questions"][0]["answers"]["none"]["passed"] = True
    run.save(result, path)
    assert run.main() == 0
    redone = json.loads(path.read_text())["chats"][0]["questions"][0]
    assert redone["answers"]["none"]["passed"] is False
    before = path.read_text(), path.with_suffix(".md").read_text()
    assert run.main() == 0
    assert (path.read_text(), path.with_suffix(".md").read_text()) == before
    shown = capsys.readouterr().out
    assert "NOT CLAUDE" in shown
    assert "$0.0500 e" in shown  # 10,000 x $5
    assert "$0.0170 e" in shown  # 3,000 x $5 + $0.002
    assert json.loads(path.read_text())["totals"]["chats"] == 6


def test_a_local_run_never_claims_to_have_measured_anything() -> None:
    result = _result()
    tables = run.report(result)
    text = "\n".join(t.text() + t.markdown() for t in tables).lower()
    assert "measured" not in text
    assert all("local stand-in, not Claude" in t.title for t in tables)
    assert not re.search(r"\$\d+\.\d{4}(?! e\b)", text)  # each cost is an estimate
    assert {c["basis"] for c in result["totals"]["cost"].values()} == {"e"}

    result["about"]["mode"] = "live"
    tables = run.report(result)
    text = "\n".join(t.text() for t in tables)
    assert "local stand-in" not in text
    assert "$0.0500 m" in text and "$0.0400 w" in text


def test_right_values_marked_wrong_are_listed_for_a_person() -> None:
    result = _result(1)
    wrong = "It's 17,250 or 400."
    for arm in ("full", "resume"):
        row = result["chats"][0]["questions"][0]["answers"][arm]
        row |= {"text": wrong, "passed": False, "why": "gives '400'", "held": True}
    table = next(t for t in run.report(result) if "Worth a look" in t.title)
    text = table.text()
    assert text.count(wrong) == 2
    assert "full history" in text.lower() and "Resume" in text


def test_the_report_says_how_much_of_the_user_was_quoted() -> None:
    text = "\n".join(t.text() for t in run.report(_result(2)))
    # Each chat has two in the old part, and one of them was quoted.
    assert "quoted 2 of the user's 4 real short messages" in text


# --- the stand-in ---------------------------------------------------------------


async def _send(app: Any, messages: list[dict[str, Any]], **more: Any) -> Any:
    transport = httpx.ASGITransport(app=app)
    headers = {"x-api-key": claude.KEY, "anthropic-version": "2023-06-01"}
    body = {
        "model": OPUS,
        "max_tokens": 50,
        "messages": messages,
        "cache_control": {"type": "ephemeral"},
        **more,
    }
    async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
        return await client.post("/v1/messages", json=body, headers=headers)


async def test_the_stand_in_can_take_its_words_from_elsewhere() -> None:
    asked: list[Any] = []

    async def write(
        system: str, messages: list[dict[str, str]], limit: int
    ) -> tuple[str, bool]:
        asked.append((system, messages, limit))
        return "Own words.", len(asked) > 1

    app = claude.create_app(write=write)
    use = {"type": "tool_use", "id": "t", "name": "look", "input": {"at": 1}}
    result = {"type": "tool_result", "tool_use_id": "t", "content": "Found it."}
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [result]},
    ]
    reply = (await _send(app, messages, system="Be kind.")).json()
    assert reply["content"] == [{"type": "text", "text": "Own words."}]
    assert reply["stop_reason"] == "end_turn"
    system, seen, limit = asked[0]
    assert (system, limit) == ("Be kind.", 50)
    assert [m["content"] for m in seen] == [
        "Hi",
        '[Called look with {"at": 1}]',
        "[Result: Found it.]",
    ]
    assert (await _send(app, messages)).json()["stop_reason"] == "max_tokens"


async def test_the_stand_in_says_when_its_writer_fails() -> None:
    async def write(*_: Any) -> tuple[str, bool]:
        raise RuntimeError("no context left")

    response = await _send(
        claude.create_app(write=write), [{"role": "user", "content": "Hi"}]
    )
    assert response.status_code == 500
    assert "no context left" in response.text


async def test_why_the_return_is_not_one_of_the_questions() -> None:
    """Only what an earlier request ended with can be read from the cache."""
    app = claude.create_app()
    history = [
        {"role": "user", "content": "word " * 2_000},
        {"role": "assistant", "content": "Yes."},
    ]

    async def read(messages: list[dict[str, Any]]) -> int:
        reply = (await _send(app, messages)).json()
        return int(reply["usage"]["cache_read_input_tokens"])

    one, two = ({"role": "user", "content": text} for text in ("One?", "Two?"))
    assert await read([*history, one]) == 0
    assert await read([*history, two]) == 0  # the history has to be paid for again
    await read(history[:1])  # coming back with the chat's own last message
    assert await read([*history, one]) > 2_000
    assert await read([*history, two]) > 2_000


# --- the order of requests ------------------------------------------------------


class _FakeLab:
    """Answers as if everything went to plan, for 10 cents a request."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.noted: list[list[dict[str, Any]]] = []

    def spent(self) -> float:
        return len(self.sent) * 0.10

    def note_visit(self, model: str, messages: list[Any], tokens: int) -> None:
        self.noted.append(messages)

    def quotes(self, messages: list[Any], scale: float) -> str:
        return ""

    def ask(self, arm: str, body: dict[str, Any]) -> dict[str, Any]:
        returning = arm not in [a for a, _ in self.sent]
        self.sent.append((arm, body))
        if arm == "none":
            return _row(text="No idea.")
        resume = {**RESUMED, "new_summary": returning} if arm == "resume" else None
        if returning:
            return _row(resume=resume, summaries_logged=1 if resume else 0)
        return _row(resume=resume, cache_read=10_000)


def _run(lab: _FakeLab, purse: run.Purse | None = None) -> run.Run:
    longest = {"question": 100, "return": 150}
    rates = run.rates_for(OPUS)
    settings = run.SHORT_LOCAL
    return run.Run(lab, OPUS, rates, settings, purse, longest, "")  # type: ignore[arg-type]


def test_each_question_is_asked_on_its_own_after_the_return() -> None:
    lab, case = _FakeLab(), run.prepare([_chat()], 0, 0)[0]
    result = _run(lab).chat(case, None)
    assert [arm for arm, _ in lab.sent] == (
        ["none"] * 2 + ["full"] * 3 + ["resume"] * 3
    )
    history = case.messages
    for start in (2, 5):
        back, *asked = (body["messages"][1:] for _, body in lab.sent[start : start + 3])
        assert back == history[:-1]  # up to the chat's own last user message
        assert all(messages[:-1] == history for messages in asked)
        assert all(run.INSTRUCTION in messages[-1]["content"] for messages in asked)
    # Nothing one arm sends can be read from the other's cache.
    assert lab.sent[2][1]["messages"][0] != lab.sent[5][1]["messages"][0]
    # The visit three hours ago is the request before, exactly as Resume sees it.
    assert lab.noted == [lab.sent[5][1]["messages"][:-2]]
    assert not result["full"]["problem"] and not result["resume"]["problem"]


def test_a_paid_run_stops_before_the_limit() -> None:
    lab, case = _FakeLab(), run.prepare([_chat()], 0, 0)[0]
    with pytest.raises(run.OutOfMoney):
        _run(lab, run.Purse(limit=0.50)).chat(case, None)
    # One more could have gone past it.
    assert lab.spent() == pytest.approx(0.50)


def test_a_late_summary_is_the_reason_not_a_wrong_price() -> None:
    reply = {
        "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 5},
        "prism_metadata": {
            "cache_hit": False,
            "provider_used": "anthropic",
            "cost_usd": None,
            "resume": {"applied": False, "why": "the summary took too long"},
        },
    }
    lines = [{"purpose": "chat", "prompt_tokens": 100, "cost_usd": 0.1}]
    row = run.to_row(200, reply, lines, 1.0)
    assert "took too long" in run.why_invalid("resume", row)
    reply["prism_metadata"]["resume"] = {**RESUMED}  # type: ignore[index]
    row = run.to_row(200, reply, lines, 1.0)
    assert "doesn't match" in run.why_invalid("resume", row)


@pytest.mark.parametrize(
    ("answer", "wanted", "wrong"),
    [
        ("It's on January 21st.", "January 21", "January 2"),
        ("It's on the 7th of January", "7 January", "17 January"),
        ("An 85L tank.", "85", "8"),
        ("An 85-litre tank.", "85", "5"),
    ],
)
def test_dates_and_litres_dont_hide_a_number(
    answer: str, wanted: str, wrong: str
) -> None:
    assert grading.contains(answer, wanted)
    assert not grading.contains(answer, wrong)


def test_a_date_that_was_never_scheduled_counts_as_not_mentioned() -> None:
    assert grading.says_not_mentioned("We didn't schedule a date for the meeting.")
    assert not grading.says_not_mentioned("It's scheduled for 3 March.")


def test_the_example_uses_prisms_defaults_and_its_own_price_check() -> None:
    table = run.worked_example()
    rows = {row[0]: row[1:] for row in table.rows}
    # 200,000 tokens at $4 without a cache, $5 to write and $0.20 to read again.
    assert rows[run.NO_CACHE] == ["$0.80", "$0.80", "$0.80"]
    assert rows[run.FIVE] == ["$0.04", "$1.00", "$1.00"]
    assert rows[run.HOUR] == ["$0.04", "$0.04", "$1.60"]
    assert rows[run.PING_HOUR] == ["$0.04", "$0.04", "$0.16"]
    # 10,000 recent tokens, 4,000 of quotes and 4,500 of notes at $5, and Haiku
    # reading 190,000 at $0.125 or a little more, as each part has instructions.
    warm, *cold = rows[run.RESUME]
    assert warm == "$0.04"
    assert cold[0] == cold[1]
    assert 0.0925 + 0.0237 < float(cold[0][1:]) < 0.13
    text = table.text()
    assert "Estimate" in text and "200,000" in text
    assert "measured" not in text.lower().replace("not measured", "")


@pytest.mark.parametrize(
    ("name", "digits"), [("2026-12-24-live-3", 2), ("2026-12-24-live-2", 3)]
)
def test_the_readme_shows_the_saved_live_results(name: str, digits: int) -> None:
    readme = (REPO / "README.md").read_text()
    saved = json.loads((REPO / f"evals/resume/results/{name}.json").read_text())
    assert saved["about"]["mode"] == "live"
    for way in run.WAYS:
        costs = [saved["totals"]["cost"][f"{way}|{gap}"]["usd"] for gap, _ in run.GAPS]
        row = " | ".join([way, *(f"${usd:.{digits}f}" for usd in costs)])
        assert f"| {row} |" in readme


def test_the_example_is_printed_without_calling_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["run.py", "--example"])
    assert run.main() == 0
    assert "200,000" in capsys.readouterr().out


def test_a_mixed_chat_is_prose_first_and_then_logs() -> None:
    chats = run.load_chats("16-")
    (case,) = run.prepare(chats, 100_000, 0, mixed=True)
    (again,) = run.prepare(chats, 100_000, 0, mixed=True)
    assert case.messages == again.messages
    assert 95_000 < case.padding < 105_000
    # What was there stays, in order.
    assert [case.messages[i] for i in case.own] == chats[0]["messages"]

    def is_log(message: dict[str, Any]) -> bool:
        return '{"at": "' in (message.get("content") or "")

    logs = [i for i, m in enumerate(case.messages) if is_log(m)]
    size = sum(len(case.messages[i]["content"]) for i in logs)
    # Claude counts about 3.1 characters of this prose a token and 1.8 of the logs.
    assert 0.33 < size / (case.padding * 4) < 0.41
    prose = [
        i
        for i, m in enumerate(case.messages)
        if i not in case.own and not is_log(m) and len(m["content"]) > 200
    ]
    assert max(prose) < min(logs)
    # No answer is given away. The chat's own messages do hold them.
    added = [m for i, m in enumerate(case.messages) if i not in case.own]
    avoid = run.forbidden(chats[0])
    assert not any(grading.contains_any(m["content"], avoid) for m in added)


def test_a_mixed_chat_needs_a_size() -> None:
    with pytest.raises(SystemExit):
        run.parse(["--mixed"])
    assert run.parse(["--mixed", "--pad-tokens", "100000"]).mixed is True


def test_the_report_says_what_a_mixed_chat_was_filled_with() -> None:
    result = _result()
    result["about"]["mixed"] = True
    result["chats"][0]["padding_rough_tokens"] = 9
    assert "talk from the other chats, then JSON logs" in run.report(result)[0].text()
