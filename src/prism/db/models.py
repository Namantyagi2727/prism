import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String, nullable=False)
    # None means no limit. 0 stops every request.
    monthly_budget_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 4), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    api_keys: Mapped[list["ApiKey"]] = relationship("ApiKey", back_populates="team")


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("teams.id"), nullable=False
    )
    key_hash: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    key_prefix: Mapped[str] = mapped_column(String, nullable=False)
    rate_limit_rpm: Mapped[int] = mapped_column(Integer, nullable=False, default=60)
    # One of prism.core.guardrails.GuardrailMode
    guardrail_mode: Mapped[str] = mapped_column(
        String, nullable=False, default="redact"
    )
    # One of prism.core.chats.ResumeMode
    resume_mode: Mapped[str] = mapped_column(String, nullable=False, default="off")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    team: Mapped["Team"] = relationship("Team", back_populates="api_keys")
    request_logs: Mapped[list["RequestLog"]] = relationship(
        "RequestLog", back_populates="api_key"
    )


class TeamSpend(Base):
    """A running total, so checking a budget doesn't mean adding up the log."""

    __tablename__ = "team_spend"

    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("teams.id"), primary_key=True
    )
    month: Mapped[date] = mapped_column(Date, primary_key=True)  # its first day
    spent_usd: Mapped[Decimal] = mapped_column(Numeric(16, 10), nullable=False)


class ModelRoute(Base):
    __tablename__ = "model_routes"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    virtual_model: Mapped[str] = mapped_column(String, nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False)
    provider: Mapped[str] = mapped_column(String, nullable=False)
    real_model: Mapped[str] = mapped_column(String, nullable=False)
    timeout_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=60000)


class RequestLog(Base):
    __tablename__ = "request_log"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    api_key_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("api_keys.id"), nullable=False
    )
    virtual_model: Mapped[str] = mapped_column(String, nullable=False)
    # A provider, or "cache", "blocked" (guardrails) or "none" (nobody answered).
    provider_used: Mapped[str] = mapped_column(String, nullable=False)
    real_model: Mapped[str | None] = mapped_column(String, nullable=True)
    fallback_triggered: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_read_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_write_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Counted by Prism because the stream ended before the provider's own count.
    usage_estimated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    # Empty when the price isn't known. Never 0 for that.
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(16, 10), nullable=True)
    streamed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    guardrail_flag: Mapped[str | None] = mapped_column(String, nullable=True)
    error: Mapped[str | None] = mapped_column(String, nullable=True)
    attempts: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)
    # "chat" for an app's request, "summary" for one Resume made by itself.
    purpose: Mapped[str] = mapped_column(String, nullable=False, default="chat")
    # What Resume did for this request, as the app saw it in prism_metadata.
    resume: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
    )

    api_key: Mapped["ApiKey"] = relationship("ApiKey", back_populates="request_logs")


class Heartbeat(Base):
    """A minute in which Prism could save something. A missing one was downtime."""

    __tablename__ = "heartbeats"

    minute: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)


class ChatVisit(Base):
    """One request in a chat, so that Resume can tell when the chat comes back.

    The chat is only known by a fingerprint. Its text isn't stored.
    """

    __tablename__ = "chat_visits"

    # Covers the team, the model and every message the app sent.
    fingerprint: Mapped[str] = mapped_column(String, primary_key=True)
    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("teams.id"), nullable=False
    )
    follows: Mapped[str | None] = mapped_column(String, nullable=True)
    messages: Mapped[int] = mapped_column(Integer, nullable=False)
    # What the summary to go on with covers. Empty if the chat was sent whole.
    summary: Mapped[str | None] = mapped_column(String, nullable=True)
    provider: Mapped[str] = mapped_column(String, nullable=False)
    real_model: Mapped[str] = mapped_column(String, nullable=False)
    # The provider's token count divided by Prism's rough one.
    scale: Mapped[float] = mapped_column(Float, nullable=False)
    # The longest break after which this chat was still in the provider's cache.
    warm_gap_s: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )


class ChatSummary(Base):
    """What stands in for the first `cut` messages of a chat."""

    __tablename__ = "chat_summaries"

    # The fingerprint of exactly those messages, so it can't fit any other chat.
    covers: Mapped[str] = mapped_column(String, primary_key=True)
    team_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("teams.id"), nullable=False
    )
    cut: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(String, nullable=False)
    # "ready" until a cold chat needs it, then "in use" for good, in the chats whose
    # last visit names it. "refused" if the provider wouldn't take the shorter chat.
    # "gave up", with no text, if the summary model can't do this chat.
    state: Mapped[str] = mapped_column(String, nullable=False, default="ready")
    written_by: Mapped[str] = mapped_column(String, nullable=False)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(16, 10), nullable=True)
    used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
