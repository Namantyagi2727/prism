from urllib.parse import quote

from pydantic import SecretStr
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

    admin_secret: str = ""  # the admin pages stay closed without a good one
    otel_endpoint: str = ""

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
