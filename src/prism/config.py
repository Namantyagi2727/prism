from decimal import Decimal
from urllib.parse import quote

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

OPENAI_URL = "https://api.openai.com/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "prism"
    postgres_password: str = "prism"
    postgres_db: str = "prism"
    redis_url: str = "redis://localhost:6379"
    log_level: str = "INFO"

    ollama_base_url: str = "http://localhost:11434"

    # Or another service in the same format, with its models in model_routes.
    openai_base_url: str = OPENAI_URL
    openai_api_key: SecretStr = SecretStr("")

    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_api_key: SecretStr = SecretStr("")

    # Resume, which each key turns on for itself. "provider/model" for the summary.
    resume_summary_model: str = "anthropic/claude-haiku-5-5"
    resume_min_tokens: int = 20_000  # shorter chats are cheap to send again
    resume_keep_tokens: int = 10_000  # recent messages kept word for word
    resume_quote_tokens: int = 4_000  # the user's own earlier messages, likewise
    resume_wait_s: float = 30  # after this the whole chat is sent instead
    resume_chunk_tokens: int = 80_000  # read by the summary model in one go

    admin_secret: str = ""  # the admin pages stay closed without a good one
    otel_endpoint: str = ""

    # For a server on the internet: the highest monthly budget a team can have. It
    # also holds for a team without one. Empty means any budget, or none, is fine.
    max_team_budget_usd: Decimal | None = Field(default=None, ge=0)

    @property
    def database_url(self) -> str:
        user, password = (
            quote(self.postgres_user, ""),
            quote(self.postgres_password, ""),
        )
        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+asyncpg://", 1)


settings = Settings()
