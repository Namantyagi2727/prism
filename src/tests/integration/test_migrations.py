import os
import subprocess
import sys

import asyncpg
import pytest

from prism.config import settings
from tests.conftest import REPO_ROOT


@pytest.mark.integration
def test_migrations_build_what_the_models_describe() -> None:
    # conftest already migrated an empty, plain Postgres 16.
    check = subprocess.run(
        [sys.executable, "-m", "alembic", "check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr


@pytest.mark.integration
async def test_an_older_database_loses_its_cache_table_and_nothing_else() -> None:
    url = settings.sqlalchemy_url.replace("+asyncpg", "")
    admin = await asyncpg.connect(url)
    await admin.execute("DROP DATABASE IF EXISTS older")
    await admin.execute("CREATE DATABASE older")
    env = {**os.environ, "POSTGRES_DB": "older"}

    def alembic(*command: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "alembic", *command],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )

    alembic("upgrade", "5ed93aa332ed")
    older = await asyncpg.connect(url.rsplit("/", 1)[0] + "/older")
    # A new database never gets this table, so stand in for one that has it.
    await older.execute("CREATE TABLE prompt_cache (id uuid)")
    routes = await older.fetchval("SELECT count(*) FROM model_routes")
    alembic("upgrade", "head")
    assert await older.fetchval("SELECT to_regclass('prompt_cache')") is None
    assert await older.fetchval("SELECT count(*) FROM model_routes") == routes > 0
    await older.close()
    await admin.execute("DROP DATABASE older")
    await admin.close()
