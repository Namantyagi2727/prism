import uuid
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from prometheus_client import REGISTRY
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from prism.db.models import ModelRoute, RequestLog
from prism.main import app

ADMIN_HEADERS = {"Authorization": "Bearer change-me-in-production"}


@pytest.fixture
async def api_key(db: AsyncSession) -> str:
    """Create a team + key and return the raw API key."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        team = await client.post(
            "/admin/teams", json={"name": "chat-test"}, headers=ADMIN_HEADERS
        )
        key_resp = await client.post(
            "/admin/keys",
            json={"team_id": team.json()["id"]},
            headers=ADMIN_HEADERS,
        )
    return str(key_resp.json()["key"])


@pytest.mark.integration
@pytest.mark.requires_ollama
async def test_chat_completions_returns_openai_shape(
    api_key: str, db: AsyncSession
) -> None:
    # Requires: ollama serve (with llama3.2:3b pulled)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "fast",
                "messages": [
                    {"role": "user", "content": "Reply with just the word PONG"}
                ],
            },
            headers={"Authorization": f"Bearer {api_key}"},
        )

    assert response.status_code == 200
    data = response.json()

    assert "choices" in data
    assert "usage" in data
    assert data["usage"]["prompt_tokens"] > 0

    meta = data["prism_metadata"]
    assert meta["provider_used"] == "ollama"
    assert meta["cache_hit"] is False
    assert meta["latency_ms"] > 0


@pytest.mark.integration
@pytest.mark.requires_ollama
async def test_chat_logs_request(api_key: str, db: AsyncSession) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "fast",
                "messages": [{"role": "user", "content": "Say hi"}],
            },
            headers={"Authorization": f"Bearer {api_key}"},
        )

    result = await db.execute(
        select(RequestLog).order_by(RequestLog.created_at.desc()).limit(1)
    )
    log = result.scalar_one_or_none()
    assert log is not None
    assert log.provider_used == "ollama"
    assert log.status_code == 200
    assert log.prompt_tokens is not None and log.prompt_tokens > 0


@pytest.mark.integration
async def test_chat_rejects_invalid_key() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer prism_invalid_key"},
        )
    assert response.status_code == 401


@pytest.mark.integration
async def test_mock_fast_routes_to_openai_mock_only(api_key: str) -> None:
    """mock-fast exists for load testing: isolates gateway overhead from
    real Ollama inference latency by routing only to the deterministic
    openai mock, never touching a real provider."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-fast",
                "messages": [{"role": "user", "content": "Say hi"}],
            },
            headers={"Authorization": f"Bearer {api_key}"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["prism_metadata"]["provider_used"] == "openai"
    assert data["prism_metadata"]["fallback_triggered"] is False


async def _ask_openai_mock(
    db: AsyncSession, api_key: str, real_model: str
) -> tuple[dict[str, object], RequestLog, float | None]:
    """Returns the metadata, the log row and the cost metric for one request."""
    name = f"price-test-{uuid.uuid4().hex[:8]}"  # new name, so never cached
    db.add(
        ModelRoute(
            virtual_model=name, priority=1, provider="openai", real_model=real_model
        )
    )
    await db.commit()

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": name, "messages": [{"role": "user", "content": "Say hi"}]},
            headers={"Authorization": f"Bearer {api_key}"},
        )
    assert response.status_code == 200

    log = await db.execute(select(RequestLog).where(RequestLog.virtual_model == name))
    metric = REGISTRY.get_sample_value(
        "prism_cost_usd_total", {"virtual_model": name, "provider_used": "openai"}
    )
    return response.json()["prism_metadata"], log.scalar_one(), metric


@pytest.mark.integration
async def test_unknown_price_is_reported_as_unknown(
    api_key: str, db: AsyncSession
) -> None:
    meta, log, metric = await _ask_openai_mock(db, api_key, "gpt-imaginary-9")
    assert meta["cost_usd"] is None
    assert meta["cost_note"] == "price unknown"
    assert log.cost_usd is None
    assert log.prompt_tokens == 10  # the rest of the row is still filled in
    assert metric is None


@pytest.mark.integration
async def test_known_price_is_reported_without_a_note(
    api_key: str, db: AsyncSession
) -> None:
    # The mock always reports 10 tokens in and 5 out.
    meta, log, metric = await _ask_openai_mock(db, api_key, "gpt-4o-mini")
    assert meta["cost_usd"] == pytest.approx(0.0000045)
    assert "cost_note" not in meta
    assert log.cost_usd == Decimal("0.000005")  # the column keeps six decimals
    assert metric == pytest.approx(0.0000045)
