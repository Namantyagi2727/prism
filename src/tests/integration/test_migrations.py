"""Migrations on a database that already has something in it."""

import os
import subprocess
import sys
from collections.abc import AsyncIterator

import asyncpg
import pytest

from prism.config import settings
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration
BEFORE_BUDGETS = "b7c1d2e3f4a5"
NAME = "migrations"


def _alembic(*command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "alembic", *command],
        cwd=REPO_ROOT,
        env={**os.environ, "POSTGRES_DB": NAME},
        capture_output=True,
        text=True,
    )


@pytest.fixture
async def database() -> AsyncIterator[asyncpg.Connection]:
    """A second database, so the other tests keep theirs."""
    url = settings.sqlalchemy_url.replace("+asyncpg", "")
    admin = await asyncpg.connect(url)
    await admin.execute(f"DROP DATABASE IF EXISTS {NAME}")
    await admin.execute(f"CREATE DATABASE {NAME}")
    assert _alembic("upgrade", BEFORE_BUDGETS).returncode == 0
    db = await asyncpg.connect(url.rsplit("/", 1)[0] + f"/{NAME}")
    yield db
    await db.close()
    await admin.execute(f"DROP DATABASE {NAME}")
    await admin.close()


def test_migrations_build_what_the_models_describe() -> None:
    # conftest already migrated an empty, plain Postgres 16.
    check = subprocess.run(
        [sys.executable, "-m", "alembic", "check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr


async def test_up_down_and_up_again(database: asyncpg.Connection) -> None:
    await database.execute(
        "INSERT INTO teams (id, name, monthly_budget_usd) VALUES "
        "(gen_random_uuid(), 'none set', 0), (gen_random_uuid(), 'fifty', 50)"
    )
    budgets = "SELECT name, monthly_budget_usd FROM teams ORDER BY name"
    for step in ("upgrade head", f"downgrade {BEFORE_BUDGETS}", "upgrade head"):
        done = _alembic(*step.split())
        assert done.returncode == 0, done.stderr
    assert [tuple(r) for r in await database.fetch(budgets)] == [
        ("fifty", 50),
        ("none set", None),
    ]


@pytest.mark.parametrize(
    "change",
    [
        "INSERT INTO team_spend SELECT id, '2026-12-01', 49.5 FROM teams",
        "UPDATE teams SET monthly_budget_usd = 0",
        "UPDATE teams SET monthly_budget_usd = 0.004",
        "INSERT INTO api_keys (id, team_id, key_hash, key_prefix, rate_limit_rpm, "
        "is_active, guardrail_mode) "
        "SELECT gen_random_uuid(), id, 'h', 'p', 60, true, 'block' FROM teams",
    ],
)
async def test_going_back_never_loses_limits_or_spend(
    database: asyncpg.Connection, change: str
) -> None:
    await database.execute(
        "INSERT INTO teams (id, name, monthly_budget_usd) "
        "VALUES (gen_random_uuid(), 'a', 50)"
    )
    assert _alembic("upgrade", "head").returncode == 0
    await database.execute(change)
    refused = _alembic("downgrade", BEFORE_BUDGETS)
    assert refused.returncode != 0
    assert "would lose" in refused.stderr
    await database.execute("SELECT * FROM team_spend")  # nothing was undone


async def test_keys_and_logs_from_before_resume_stay_as_they_were(
    database: asyncpg.Connection,
) -> None:
    assert _alembic("upgrade", "c8d2e3f4a5b6").returncode == 0
    await database.execute(
        "INSERT INTO teams (id, name) VALUES (gen_random_uuid(), 'a');"
        "INSERT INTO api_keys (id, team_id, key_hash, key_prefix, rate_limit_rpm, "
        "is_active, guardrail_mode) "
        "SELECT gen_random_uuid(), id, 'h', 'p', 60, true, 'redact' FROM teams;"
        "INSERT INTO request_log (id, api_key_id, virtual_model, provider_used, "
        "status_code, fallback_triggered, cache_hit) "
        "SELECT gen_random_uuid(), id, 'fast', 'ollama', 200, false, false "
        "FROM api_keys"
    )
    done = _alembic("upgrade", "head")
    assert done.returncode == 0, done.stderr
    assert await database.fetchval("SELECT resume_mode FROM api_keys") == "off"
    assert await database.fetchval("SELECT purpose FROM request_log") == "chat"
    same = _alembic("check")
    assert same.returncode == 0, same.stdout + same.stderr


async def test_an_older_database_loses_its_cache_table_and_nothing_else(
    database: asyncpg.Connection,
) -> None:
    assert _alembic("downgrade", "5ed93aa332ed").returncode == 0
    # A new database never gets this table, so stand in for one that has it.
    await database.execute("CREATE TABLE prompt_cache (id uuid)")
    routes = await database.fetchval("SELECT count(*) FROM model_routes")
    assert _alembic("upgrade", BEFORE_BUDGETS).returncode == 0
    assert await database.fetchval("SELECT to_regclass('prompt_cache')") is None
    assert await database.fetchval("SELECT count(*) FROM model_routes") == routes > 0
