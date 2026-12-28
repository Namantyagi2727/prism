import secrets
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from prism.config import settings
from prism.core.chats import ResumeMode
from prism.core.guardrails import GuardrailMode
from prism.core.router import PROVIDERS
from prism.core.security import generate_api_key
from prism.db.models import ApiKey, Team
from prism.db.session import get_db

router = APIRouter(prefix="/admin", tags=["admin"])
_bearer = HTTPBearer()
_MIN_SECRET = 16
_OLD_DEFAULT = "change-me-in-production"  # public, and still in older .env files


def require_admin(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> None:
    refuse_weak_secret()
    if not secrets.compare_digest(
        credentials.credentials.encode(), settings.admin_secret.encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid admin secret")


def refuse_weak_secret() -> None:
    """Whoever gets in can hand out keys that spend the owner's money."""
    secret = settings.admin_secret
    if len(secret) < _MIN_SECRET or secret == _OLD_DEFAULT:
        raise HTTPException(
            status_code=503,
            detail="To use the admin pages, set ADMIN_SECRET to a password of your "
            f"own with at least {_MIN_SECRET} characters",
        )


# Requests stop once this much is spent in a calendar month (UTC). 0 stops all
# of them, null means no limit.
Budget = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=4)]
RateLimit = Annotated[int, Field(ge=0, le=2_000_000_000)]


def _refuse_too_high(budget: Decimal | None) -> None:
    limit = settings.max_team_budget_usd
    if limit is not None and (budget is None or budget > limit):
        raise HTTPException(
            status_code=400,
            detail="Every team on this server needs a monthly_budget_usd of at most "
            f"${limit.normalize():f}",
        )


class CreateTeamRequest(BaseModel):
    name: str
    monthly_budget_usd: Budget | None = Decimal(50)


class UpdateTeamRequest(BaseModel):
    monthly_budget_usd: Budget | None


class CreateKeyRequest(BaseModel):
    team_id: uuid.UUID
    rate_limit_rpm: RateLimit = 60
    guardrail_mode: GuardrailMode = "redact"
    resume_mode: ResumeMode = "off"


class UpdateKeyRequest(BaseModel):
    rate_limit_rpm: RateLimit | None = None
    guardrail_mode: GuardrailMode | None = None
    resume_mode: ResumeMode | None = None


@router.post("/teams", status_code=201, dependencies=[Depends(require_admin)])
async def create_team(
    body: CreateTeamRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    _refuse_too_high(body.monthly_budget_usd)
    team = Team(name=body.name, monthly_budget_usd=body.monthly_budget_usd)
    db.add(team)
    await db.commit()
    await db.refresh(team)
    return _describe_team(team)


def _describe_team(team: Team) -> dict[str, object]:
    budget = team.monthly_budget_usd
    return {
        "id": str(team.id),
        "name": team.name,
        "monthly_budget_usd": None if budget is None else float(budget),
    }


@router.patch("/teams/{team_id}", dependencies=[Depends(require_admin)])
async def update_team(
    team_id: uuid.UUID,
    body: UpdateTeamRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    _refuse_too_high(body.monthly_budget_usd)
    team = await db.get(Team, team_id)
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")
    team.monthly_budget_usd = body.monthly_budget_usd
    await db.commit()
    return _describe_team(team)


@router.post("/keys", status_code=201, dependencies=[Depends(require_admin)])
async def create_key(
    body: CreateKeyRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    result = await db.execute(select(Team).where(Team.id == body.team_id))
    team = result.scalar_one_or_none()
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")

    raw_key, key_hash, key_prefix = generate_api_key()
    api_key = ApiKey(
        team_id=body.team_id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        rate_limit_rpm=body.rate_limit_rpm,
        guardrail_mode=body.guardrail_mode,
        resume_mode=body.resume_mode,
    )
    db.add(api_key)
    await db.commit()
    await db.refresh(api_key)
    return {"id": str(api_key.id), "key": raw_key, "key_prefix": key_prefix}


@router.patch("/keys/{key_id}", dependencies=[Depends(require_admin)])
async def update_key(
    key_id: uuid.UUID,
    body: UpdateKeyRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    api_key = await db.get(ApiKey, key_id)
    if api_key is None:
        raise HTTPException(status_code=404, detail="Key not found")
    if body.rate_limit_rpm is not None:
        api_key.rate_limit_rpm = body.rate_limit_rpm
    if body.guardrail_mode is not None:
        api_key.guardrail_mode = body.guardrail_mode
    if body.resume_mode is not None:
        api_key.resume_mode = body.resume_mode
    await db.commit()
    return {
        "id": str(api_key.id),
        "rate_limit_rpm": api_key.rate_limit_rpm,
        "guardrail_mode": api_key.guardrail_mode,
        "resume_mode": api_key.resume_mode,
    }


@router.delete("/keys/{key_id}", dependencies=[Depends(require_admin)])
async def revoke_key(
    key_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    result = await db.execute(select(ApiKey).where(ApiKey.id == key_id))
    api_key = result.scalar_one_or_none()
    if api_key is None:
        raise HTTPException(status_code=404, detail="Key not found")

    api_key.is_active = False
    api_key.revoked_at = datetime.now(UTC)
    await db.commit()
    return {"revoked": True}


@router.get("/providers", dependencies=[Depends(require_admin)])
async def list_providers() -> dict[str, object]:
    """Which providers can be used. Says whether a key is set, never what it is."""
    return {
        "providers": [
            {"name": name, "configured": provider.configured}
            for name, provider in PROVIDERS.items()
        ]
    }
