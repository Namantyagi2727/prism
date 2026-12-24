import os
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool
from testcontainers.core.container import Reaper
from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

REPO_ROOT = Path(__file__).resolve().parents[2]

_postgres: PostgresContainer | None = None
_redis: RedisContainer | None = None


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "integration: spins up postgres + redis via testcontainers"
    )
    config.addinivalue_line(
        "markers",
        "requires_ollama: requires a live Ollama server with llama3.2:3b pulled",
    )

    global _postgres, _redis
    _postgres = PostgresContainer(
        "postgres:16", username="prism", password="prism", dbname="prism"
    )
    _redis = RedisContainer("redis:7-alpine")
    Reaper.get_instance()  # both containers share it, so it has to come first
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda c: c.start(), (_postgres, _redis)))

    # Must land before the first import of prism.config anywhere in the
    # process — its module-level `settings = Settings()` and the SQLAlchemy
    # engine created at prism.db.session import time both bind immediately.
    os.environ["POSTGRES_HOST"] = _postgres.get_container_host_ip()
    os.environ["POSTGRES_PORT"] = str(_postgres.get_exposed_port(5432))
    os.environ["POSTGRES_USER"] = "prism"
    os.environ["POSTGRES_PASSWORD"] = "prism"
    os.environ["POSTGRES_DB"] = "prism"
    os.environ["REDIS_URL"] = (
        f"redis://{_redis.get_container_host_ip()}:{_redis.get_exposed_port(6379)}"
    )

    # A developer's .env may hold real keys. Tests must never use them.
    os.environ["ADMIN_SECRET"] = "only-for-the-tests"
    for provider in ("OPENAI", "ANTHROPIC"):
        os.environ[f"{provider}_API_KEY"] = ""
        os.environ[f"{provider}_BASE_URL"] = "http://127.0.0.1:9"

    from alembic.config import Config

    from alembic import command

    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    command.upgrade(alembic_cfg, "head")


def pytest_unconfigure(config: pytest.Config) -> None:
    if _redis is not None:
        _redis.stop()
    if _postgres is not None:
        _postgres.stop()


@pytest_asyncio.fixture
async def db() -> AsyncGenerator[AsyncSession, None]:
    from prism.config import settings

    # NullPool prevents connection reuse across event loop boundaries in tests
    engine = create_async_engine(settings.sqlalchemy_url, poolclass=NullPool)
    session_factory = async_sessionmaker(
        engine, expire_on_commit=False, class_=AsyncSession
    )
    async with session_factory() as session:
        yield session
    await engine.dispose()


ADMIN_HEADERS = {"Authorization": "Bearer only-for-the-tests"}

NewKey = Callable[..., Awaitable[str]]


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncClient]:
    from prism.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest_asyncio.fixture
async def new_key(client: AsyncClient) -> NewKey:
    """Make a team with one key. Returns the key."""

    async def make(budget: float | None = 50, **key_options: object) -> str:
        team = await client.post(
            "/admin/teams",
            json={"name": "test", "monthly_budget_usd": budget},
            headers=ADMIN_HEADERS,
        )
        key = await client.post(
            "/admin/keys",
            json={"team_id": team.json()["id"], **key_options},
            headers=ADMIN_HEADERS,
        )
        assert key.status_code == 201, key.text
        return str(key.json()["key"])

    return make


@pytest.fixture(autouse=True)
def fresh_circuits() -> None:
    """A provider one test broke shouldn't be skipped in the next."""
    from prism.core.circuit_breaker import circuit_breaker

    circuit_breaker.reset()
