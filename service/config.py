"""Настройки сервиса: секреты берутся только из окружения или .env."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./service.db"
    model_path: Path = ROOT / "models" / "service_model.json"
    jwt_secret: SecretStr = Field(min_length=32)
    admin_username: str = Field(default="admin", min_length=1)
    admin_password: SecretStr = Field(min_length=12)
    token_ttl_minutes: int = Field(default=30, ge=1, le=1440)
