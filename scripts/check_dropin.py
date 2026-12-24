"""Check that an app using the openai package works on Prism unchanged.

    uv run --extra dev python scripts/check_dropin.py [--live]

Ollama is real. Claude is a local stand-in, or the real API with --live.

Starts its own Postgres, Redis and Prism, and removes them afterwards. It needs
Docker, and Ollama with llama3.2:3b. With --live, Prism takes ANTHROPIC_API_KEY
from .env as usual, and the run cost about three cents on 2026-12-24. The only
other command here that calls the real Claude API is evals/resume/run.py --live.
"""

import argparse
import asyncio
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import openai
from testcontainers.core.container import Reaper
from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tests.standins import claude  # noqa: E402
from tests.standins.server import free_port, serve  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OFF = "http://127.0.0.1:9"  # nothing listens here
HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-6"
ADMIN_SECRET = secrets.token_hex(16)
WEATHER: Any = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


@dataclass
class Setup:
    normal: str  # Prism with everything on
    ollama_off: str
    claude_off: str

    def key(self, budget: float = 5) -> str:
        with httpx.Client(
            base_url=self.normal, headers={"Authorization": f"Bearer {ADMIN_SECRET}"}
        ) as admin:
            team = {"name": "check", "monthly_budget_usd": budget}
            team_id = admin.post("/admin/teams", json=team).json()["id"]
            key = admin.post("/admin/keys", json={"team_id": team_id}).json()["key"]
        return str(key)

    def app(self, address: str = "", key: str = "") -> openai.OpenAI:
        """What an app does to use Prism: change the address and the key."""
        return openai.OpenAI(
            base_url=f"{address or self.normal}/v1",
            api_key=key or self.key(),
            max_retries=0,
            timeout=120,
        )


def expect(condition: object, problem: object) -> None:
    if not condition:
        raise AssertionError(str(problem))


def ask(text: str) -> Any:
    # The number keeps Prism's own cache from answering.
    return [{"role": "user", "content": f"(Request {uuid.uuid4().int % 10**6}) {text}"}]


def answered_by(reply: Any, provider: str) -> str:
    meta = reply.prism_metadata
    expect(meta["provider_used"] == provider, f"answered by {meta['provider_used']}")
    cost = meta.get("cost_usd")
    return f"{meta['model']}, {'price unknown' if cost is None else f'${cost:.6f}'}"


# --- the checks ---------------------------------------------------------------


def normal_reply(app: openai.OpenAI, model: str, provider: str) -> str:
    reply = app.chat.completions.create(
        model=model, messages=ask("Say hello in five words."), max_tokens=1000
    )
    expect(reply.choices[0].message.content, "empty reply")
    expect(reply.usage and reply.usage.prompt_tokens > 0, "no token count")
    return answered_by(reply, provider)


def streamed_reply(app: openai.OpenAI, model: str, provider: str) -> str:
    stream = app.chat.completions.create(
        model=model,
        messages=ask("Count from one to ten in words."),
        max_tokens=1000,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)
    pieces = [c.choices[0].delta.content for c in chunks if c.choices]
    pieces = [p for p in pieces if p]
    expect(len(pieces) > 1, f"arrived in {len(pieces)} piece(s)")
    expect(chunks[-1].usage and chunks[-1].usage.completion_tokens > 0, "no usage")
    finish = next(c for c in chunks if c.choices and c.choices[0].finish_reason)
    expect(finish.choices[0].finish_reason == "stop", finish.choices[0].finish_reason)
    return f"{len(pieces)} pieces, {answered_by(finish, provider)}"


def tool_call(app: openai.OpenAI, model: str, provider: str) -> str:
    messages = ask("What's the weather in Paris right now? Use the tool.")
    options: Any = {"temperature": 0} if provider == "ollama" else {}
    first = app.chat.completions.create(
        model=model, messages=messages, tools=[WEATHER], max_tokens=1000, **options
    )
    message = first.choices[0].message
    expect(message.tool_calls, f"no tool call: {message.content!r}")
    expect(first.choices[0].finish_reason == "tool_calls", "wrong finish_reason")
    call: Any = message.tool_calls[0]  # type: ignore[index]
    city = json.loads(call.function.arguments)["city"]
    expect(call.function.name == "get_weather" and "Paris" in city, call)

    # Send the reply object straight back, as the package's own examples do.
    result = {"role": "tool", "tool_call_id": call.id, "content": "Sunny, 31 C"}
    second = app.chat.completions.create(
        model=model,
        messages=[*messages, message, result],
        tools=[WEATHER],
        max_tokens=1000,
        **options,
    )
    text = second.choices[0].message.content or ""
    expect("31" in text or "sunny" in text.lower(), f"ignored the result: {text!r}")
    return f"called with {city!r}, used the result, {answered_by(second, provider)}"


def streamed_tool_call(app: openai.OpenAI, model: str, provider: str) -> str:
    stream = app.chat.completions.create(
        model=model,
        messages=ask("What's the weather in Paris right now? Use the tool."),
        tools=[WEATHER],
        max_tokens=1000,
        stream=True,
    )
    name, arguments = "", ""
    for chunk in stream:
        for call in (chunk.choices[0].delta.tool_calls or []) if chunk.choices else []:
            expect(call.function, "a tool call without a function")
            name += call.function.name or ""  # type: ignore[union-attr]
            arguments += call.function.arguments or ""  # type: ignore[union-attr]
    expect(name == "get_weather" and "Paris" in json.loads(arguments)["city"], name)
    return arguments


def failover(app: openai.OpenAI, model: str, provider: str) -> str:
    plain = app.chat.completions.create(model=model, messages=ask("Say hello."))
    expect(plain.prism_metadata["fallback_triggered"], "no failover")  # type: ignore[attr-defined]
    streamed_reply(app, model, provider)
    return f"plain and streamed, {answered_by(plain, provider)}"


def prompt_cache(app: openai.OpenAI) -> str:
    notes = f"Meeting notes {uuid.uuid4()}. " + "The team agreed on the plan. " * 400
    messages: Any = [
        {"role": "system", "content": notes},
        {"role": "user", "content": "What did the team agree on? One line."},
    ]
    first = app.chat.completions.create(model=HAIKU, messages=messages, max_tokens=1000)
    messages += [first.choices[0].message, {"role": "user", "content": "Thanks. And?"}]
    second = app.chat.completions.create(
        model=HAIKU, messages=messages, max_tokens=1000
    )
    written = first.usage.prompt_tokens_details.cache_write_tokens  # type: ignore
    read = second.usage.prompt_tokens_details.cached_tokens  # type: ignore
    expect(written and read, f"wrote {written}, read {read}")
    return f"wrote {written} tokens, then read {read} of {second.usage.prompt_tokens}"  # type: ignore


def budget_runs_out(setup: Setup) -> str:
    app = setup.app(key=setup.key(budget=0.0001))
    spent = 0.0
    for sent in range(10):
        try:
            reply = app.chat.completions.create(
                model=OPUS, messages=ask("Name a colour."), max_tokens=200
            )
            spent += reply.prism_metadata["cost_usd"]  # type: ignore[attr-defined]
        except openai.RateLimitError as exc:
            expect(sent > 0, "refused before anything was spent")
            expect(exc.code == "insufficient_quota", exc.code)
            return f"$0.0001 budget, {sent} answered (${spent:.6f}), then refused"
    raise AssertionError("never refused")


def hang_up_while_thinking(app: openai.OpenAI, db_port: int, live: bool) -> str:
    """Leave during a long think. Prism reads on for 15 seconds, then estimates."""
    question = (
        "Find every positive integer n below 5000 for which n^2 + n + 41 has "
        "exactly three prime factors. Check each one by hand."
    )
    stream = app.chat.completions.create(
        model=OPUS,
        messages=ask(question if live else "[[think:25]]"),
        max_tokens=30000,
        reasoning_effort="high",
        stream=True,
    )
    next(stream)
    stream.close()
    for _ in range(50):
        time.sleep(0.5)
        if row := asyncio.run(last_hang_up(db_port)):
            break
    expect(row, "nothing was logged")
    tokens, estimated, cost = row  # type: ignore[misc]
    expect(estimated, "Claude was done too soon to test this. Ask something harder")
    expect(tokens > 100, f"only {tokens} tokens counted")
    return f"left at once, {tokens} tokens of thinking counted, ${cost:.6f}"


async def last_hang_up(port: int) -> tuple[int, bool, float] | None:
    db = await asyncpg.connect(
        host="127.0.0.1", port=port, user="prism", password="prism", database="prism"
    )
    row = await db.fetchrow(
        "SELECT completion_tokens, usage_estimated, cost_usd FROM request_log "
        "WHERE status_code = 499"
    )
    await db.close()
    return (row[0], row[1], float(row[2])) if row else None


def clear_errors(setup: Setup) -> str:
    app = setup.app()
    try:
        app.chat.completions.create(model=HAIKU, messages=ask("Hi"), temperature=0.2)
        raise AssertionError("temperature was dropped without a word")
    except openai.BadRequestError as exc:
        expect(exc.param == "temperature", exc.param)
    try:
        app.chat.completions.create(model="no-such-model", messages=ask("Hi"))
        raise AssertionError("an unknown model was answered")
    except openai.NotFoundError as exc:
        expect(exc.code == "model_not_found", exc.code)
    try:
        setup.app(key="prism_wrong").chat.completions.create(
            model="fast", messages=ask("Hi")
        )
        raise AssertionError("a wrong key was accepted")
    except openai.AuthenticationError:
        pass
    return "unsupported field, unknown model and wrong key"


def health_is(setup: Setup, status: str) -> str:
    said = httpx.get(f"{setup.normal}/readyz").json()["status"]
    expect(said == status, f"/readyz says {said}")
    return f"/readyz says {said}"


# --- running them -------------------------------------------------------------


def start_prism(env: dict[str, str], log: Any) -> tuple[subprocess.Popen[bytes], str]:
    port = free_port()
    command = ["uvicorn", "prism.main:app", "--port", str(port)]
    process = subprocess.Popen(
        [sys.executable, "-m", *command], cwd=REPO, env=env, stdout=log, stderr=log
    )
    return process, f"http://127.0.0.1:{port}"


def wait_until_ready(address: str) -> None:
    for _ in range(150):
        try:
            if httpx.get(f"{address}/readyz").json().get("status") == "ready":
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Prism didn't start at {address}")


def stop(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    process.wait(timeout=15)


async def totals(port: int) -> tuple[int, float]:
    db = await asyncpg.connect(
        host="127.0.0.1", port=port, user="prism", password="prism", database="prism"
    )
    row = await db.fetchrow("SELECT count(*), sum(cost_usd) FROM request_log")
    await db.close()
    return int(row[0]), float(row[1] or 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # type: ignore
    parser.add_argument("--live", action="store_true", help="use the real Claude API")
    live = parser.parse_args().live

    try:
        models = httpx.get(f"{OLLAMA}/api/tags").json()["models"]
    except httpx.HTTPError:
        print(f"Ollama isn't running at {OLLAMA}. Start it with: ollama serve")
        return 2
    if "llama3.2:3b" not in {m["name"] for m in models}:
        print("Ollama doesn't have the model. Get it with: ollama pull llama3.2:3b")
        return 2

    with ExitStack() as cleanup:
        log = cleanup.enter_context(tempfile.TemporaryFile())
        postgres = PostgresContainer(
            "postgres:16", username="prism", password="prism", dbname="prism"
        )
        redis = RedisContainer("redis:7-alpine")
        Reaper.get_instance()  # both containers share it, so it has to come first
        with ThreadPoolExecutor() as pool:
            for container in pool.map(lambda c: c.start(), (postgres, redis)):
                cleanup.callback(container.stop)
        db_port = int(postgres.get_exposed_port(5432))

        env = {
            **os.environ,
            "POSTGRES_HOST": "127.0.0.1",
            "POSTGRES_PORT": str(db_port),
            "POSTGRES_USER": "prism",
            "POSTGRES_PASSWORD": "prism",
            "POSTGRES_DB": "prism",
            "REDIS_URL": f"redis://127.0.0.1:{redis.get_exposed_port(6379)}",
            "OLLAMA_BASE_URL": OLLAMA,
            "OPENAI_API_KEY": "",  # so that Claude is next in line after Ollama
            "ADMIN_SECRET": ADMIN_SECRET,
            "OTEL_ENDPOINT": "",
        }
        if not live:
            env["ANTHROPIC_API_KEY"] = claude.KEY
            env["ANTHROPIC_BASE_URL"] = cleanup.enter_context(
                serve(claude.create_app())
            )
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=REPO,
            env=env,
            check=True,
            capture_output=True,
        )
        asyncio.run(add_claude_first_route(db_port))

        addresses = []
        for change in ({}, {"OLLAMA_BASE_URL": OFF}, {"ANTHROPIC_BASE_URL": OFF}):
            process, address = start_prism({**env, **change}, log)
            cleanup.callback(stop, process)
            addresses.append(address)
        for address in addresses:
            wait_until_ready(address)
        setup = Setup(*addresses)

        providers = httpx.get(
            f"{setup.normal}/admin/providers",
            headers={"Authorization": f"Bearer {ADMIN_SECRET}"},
        ).json()["providers"]
        if not {p["name"]: p["configured"] for p in providers}["anthropic"]:
            print("No ANTHROPIC_API_KEY. Put one in .env, or run without --live.")
            return 2

        claude_is = "the real API" if live else "a local stand-in, NOT the real API"
        print(f"openai package {openai.__version__}, unmodified")
        print(f"Ollama: real, {OLLAMA}\nClaude: {claude_is}\n")

        failed = run_checks(setup, redis, db_port, live)
        requests, cost = asyncio.run(totals(db_port))
        spent = f"${cost:.4f}" if live else f"${cost:.4f} if it had been real"
        print(f"\n{requests} requests logged, Claude cost {spent}")
        if failed:
            log.seek(0)
            print("\nLast lines from Prism:\n" + log.read().decode()[-3000:])
            print(f"\n{failed} FAILED")
            return 1
        print("All passed." + ("" if live else " Claude still needs a --live run."))
        return 0


async def add_claude_first_route(port: int) -> None:
    db = await asyncpg.connect(
        host="127.0.0.1", port=port, user="prism", password="prism", database="prism"
    )
    await db.execute(
        "INSERT INTO model_routes "
        "(id, virtual_model, priority, provider, real_model, timeout_ms) VALUES "
        f"(gen_random_uuid(), 'claude-first', 1, 'anthropic', '{HAIKU}', 60000), "
        "(gen_random_uuid(), 'claude-first', 2, 'ollama', 'llama3.2:3b', 60000)"
    )
    await db.close()


def run_checks(setup: Setup, redis: RedisContainer, db_port: int, live: bool) -> int:
    app = setup.app()
    no_ollama, no_claude = setup.app(setup.ollama_off), setup.app(setup.claude_off)
    checks: list[tuple[str, Callable[[], str]]] = [
        ("Hang-up, Claude", lambda: hang_up_while_thinking(app, db_port, live)),
        ("Reply, Ollama", lambda: normal_reply(app, "fast", "ollama")),
        ("Reply, Claude", lambda: normal_reply(app, HAIKU, "anthropic")),
        ("Stream, Ollama", lambda: streamed_reply(app, "fast", "ollama")),
        ("Stream, Claude", lambda: streamed_reply(app, HAIKU, "anthropic")),
        ("Tool call, Ollama", lambda: tool_call(app, "fast", "ollama")),
        ("Tool call, Claude", lambda: tool_call(app, OPUS, "anthropic")),
        ("Streamed tool call", lambda: streamed_tool_call(app, OPUS, "anthropic")),
        ("Ollama off", lambda: failover(no_ollama, "fast", "anthropic")),
        ("Claude off", lambda: failover(no_claude, "claude-first", "ollama")),
        ("Prompt cache, Claude", lambda: prompt_cache(app)),
        ("Budget runs out", lambda: budget_runs_out(setup)),
        ("Clear errors", lambda: clear_errors(setup)),
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        failed = sum(pool.map(run_check, checks))
    redis.get_wrapped_container().stop()
    after: list[tuple[str, Callable[[], str]]] = [
        ("Redis off, noticed", lambda: health_is(setup, "degraded")),
        ("Redis off, Ollama", lambda: normal_reply(app, "fast", "ollama")),
        ("Redis off, Claude", lambda: streamed_reply(app, HAIKU, "anthropic")),
    ]
    return failed + sum(map(run_check, after))


def run_check(check: tuple[str, Callable[[], str]]) -> bool:
    name, action = check
    started = time.perf_counter()
    try:
        result, detail = "PASS", action()
    except Exception as exc:
        result, detail = "FAIL", f"{type(exc).__name__}: {exc}"
    took = time.perf_counter() - started
    print(f"{result}  {name:<21} {took:5.1f}s  {detail}", flush=True)
    return result == "FAIL"


if __name__ == "__main__":
    sys.exit(main())
