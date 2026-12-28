import asyncio
import uuid
from datetime import date

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from prism.core import accounting
from prism.db.models import Team, TeamSpend
from prism.main import app

ADMIN_HEADERS = {"Authorization": "Bearer only-for-the-tests"}


@pytest.fixture
async def api_key(db: AsyncSession) -> str:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        team = await client.post(
            "/admin/teams",
            json={"name": "metrics-test"},
            headers=ADMIN_HEADERS,
        )
        key_resp = await client.post(
            "/admin/keys",
            json={"team_id": team.json()["id"], "guardrail_mode": "block"},
            headers=ADMIN_HEADERS,
        )
    return str(key_resp.json()["key"])


@pytest.mark.integration
async def test_metrics_endpoint_exposes_custom_metrics() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", follow_redirects=True
    ) as client:
        resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert b"prism_requests_total" in resp.content
    assert b"prism_request_latency_seconds" in resp.content
    assert b"prism_guardrail_blocks_total" in resp.content


@pytest.mark.integration
async def test_guardrail_block_increments_counter(api_key: str) -> None:
    from prometheus_client import REGISTRY

    before = (
        REGISTRY.get_sample_value(
            "prism_guardrail_blocks_total", {"reason": "pii_detected"}
        )
        or 0.0
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-fast",
                "messages": [
                    {
                        "role": "user",
                        "content": "My email is test@example.com, help me.",
                    }
                ],
            },
            headers={"Authorization": f"Bearer {api_key}"},
        )
    assert resp.status_code == 400
    after = (
        REGISTRY.get_sample_value(
            "prism_guardrail_blocks_total", {"reason": "pii_detected"}
        )
        or 0.0
    )
    assert after > before


@pytest.mark.integration
async def test_cache_miss_then_hit_records_metrics(api_key: str) -> None:
    from prometheus_client import REGISTRY

    # Unique, so an earlier test can't have filled the cache for this one.
    unique_temperature = (uuid.uuid4().int % 1_000_000) / 1_000_000
    payload = {
        "model": "mock-fast",
        "messages": [{"role": "user", "content": "What is 7 times 8?"}],
        "temperature": unique_temperature,
    }
    headers = {"Authorization": f"Bearer {api_key}"}

    hits_before = (
        REGISTRY.get_sample_value(
            "prism_cache_hits_total", {"virtual_model": "mock-fast"}
        )
        or 0.0
    )
    misses_before = (
        REGISTRY.get_sample_value(
            "prism_cache_misses_total", {"virtual_model": "mock-fast"}
        )
        or 0.0
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = await client.post("/v1/chat/completions", json=payload, headers=headers)
        second = await client.post(
            "/v1/chat/completions", json=payload, headers=headers
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["prism_metadata"]["cache_hit"] is True

    hits_after = (
        REGISTRY.get_sample_value(
            "prism_cache_hits_total", {"virtual_model": "mock-fast"}
        )
        or 0.0
    )
    misses_after = (
        REGISTRY.get_sample_value(
            "prism_cache_misses_total", {"virtual_model": "mock-fast"}
        )
        or 0.0
    )
    assert hits_after > hits_before
    assert misses_after > misses_before


@pytest.mark.integration
async def test_what_the_alerts_need_is_measured(
    db: AsyncSession, api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus_client import REGISTRY

    def spent() -> float:
        return REGISTRY.get_sample_value("prism_spent_this_month_usd") or 0

    await accounting.note_spending()
    before = spent()
    team = await db.scalar(select(Team.id).limit(1))
    assert team
    for month, amount in (("2020-01-01", 100), (accounting._this_month(), "0.75")):
        row = insert(TeamSpend).values(
            team_id=team, month=date.fromisoformat(str(month)), spent_usd=amount
        )
        await db.execute(
            row.on_conflict_do_update(
                index_elements=[TeamSpend.team_id, TeamSpend.month],
                set_={"spent_usd": TeamSpend.spent_usd + row.excluded.spent_usd},
            )
        )
    await db.commit()
    await accounting.note_spending()
    assert spent() == pytest.approx(before + 0.75)

    used = REGISTRY.get_sample_value("prism_disk_used_ratio")
    assert used is not None and 0 < used < 1


@pytest.mark.integration
async def test_an_outage_does_not_stop_the_spending_from_being_noted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter([OSError("secret host"), None, asyncio.CancelledError()])
    calls = 0

    async def note() -> None:
        nonlocal calls
        calls += 1
        if result := next(results):
            raise result

    async def no_wait(_: float) -> None: ...

    monkeypatch.setattr(accounting, "note_spending", note)
    monkeypatch.setattr(accounting, "_sleep", no_wait)
    with pytest.raises(asyncio.CancelledError):
        await accounting.keep_noting_spending()
    assert calls == 3
