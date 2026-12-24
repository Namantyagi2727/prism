import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine

from prism.api import health
from prism.main import app


async def test_liveness_returns_ok() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readyz_503_when_postgres_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "postgresql+asyncpg://prism:hunter2@127.0.0.1:9/prism"
    monkeypatch.setattr(health, "engine", create_async_engine(url))
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/readyz")

    assert response.status_code == 503
    # Anyone can ask, so no address and no driver's own words.
    assert response.json() == {"detail": {"errors": ["postgres: unreachable"]}}


@pytest.mark.integration
async def test_readyz_returns_ready_when_deps_up() -> None:
    # Run first: docker-compose up -d postgres redis
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/readyz")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["postgres"] == "ok"
    assert data["redis"] == "ok"
