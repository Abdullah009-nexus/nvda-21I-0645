"""Runtime settings, read from the environment (or a local .env file).

Only deployment facts live here. There is deliberately no field for any drift, quality-gate or
probability threshold: those are frozen in ``policy.py`` and ``extra="ignore"`` means setting
an environment variable with such a name has no effect.
"""
from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OFFLINE = "offline"
REPLAY = "replay"


class ConfigError(ValueError):
    """The configuration cannot run the requested mode."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    roll_no: str = "21I-0645"
    data_mode: str = OFFLINE
    dataset_path: str = "/data/nvda.csv"
    market_api_url: str = ""
    market_api_token: str = Field(default="", repr=False)  # never shown in logs or reprs
    session_id: str = ""
    poll_seconds: float = 5.0
    bars_limit: int = 750
    evidence_path: str = "/evidence"
    models_path: str = "/models"
    mlflow_tracking_uri: str | None = None
    slack_webhook_url: str = Field(default="", repr=False)  # read by Alertmanager, not the app

    @field_validator("roll_no", mode="before")
    @classmethod
    def _keep_string(cls, value: object) -> str:
        return str(value)  # roll numbers are strings: preserve case and leading zeroes

    @field_validator("data_mode")
    @classmethod
    def _known_mode(cls, value: str) -> str:
        mode = value.strip().lower()
        if mode not in (OFFLINE, REPLAY):
            raise ValueError(f"DATA_MODE must be '{OFFLINE}' or '{REPLAY}', got {value!r}")
        return mode

    @field_validator("bars_limit")
    @classmethod
    def _bars_range(cls, value: int) -> int:
        if not 1 <= value <= 1500:
            raise ValueError("BARS_LIMIT must be between 1 and 1500")
        return value

    @field_validator("poll_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("POLL_SECONDS must be positive")
        return value

    @property
    def is_replay(self) -> bool:
        return self.data_mode == REPLAY

    def validate_for_mode(self) -> None:
        """Offline needs nothing central; replay must have every credential or fail loudly."""
        if not self.is_replay:
            return
        missing = [name for name, value in (
            ("MARKET_API_URL", self.market_api_url), ("MARKET_API_TOKEN", self.market_api_token),
            ("SESSION_ID", self.session_id)) if not value.strip()]
        if missing:
            raise ConfigError("DATA_MODE=replay needs " + ", ".join(missing)
                              + " (set them in .env); refusing to start")
        if self.market_api_url.rstrip("/").endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without /v1")
