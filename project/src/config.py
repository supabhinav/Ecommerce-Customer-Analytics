"""Application settings.

Every configurable path, port and threshold is resolved here so that nothing
downstream hardcodes a filesystem layout. Values come from the environment (or
a local .env), which is what lets the same image run under docker compose,
Streamlit Cloud and a developer's laptop without code changes.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


class Settings(BaseSettings):
    """Runtime configuration, overridable by environment variable."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        # Guards against pydantic reserving the `model_` prefix on our fields.
        protected_namespaces=(),
        # A mistyped key must not end up in the startup log.
        hide_input_in_errors=True,
    )

    # --- Identity -----------------------------------------------------------
    app_name: str = "ecommerce-customer-analytics"
    api_version: str = "v1"
    environment: Literal["local", "docker", "production"] = "local"

    # --- Paths --------------------------------------------------------------
    data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "processed_online_retail_II.csv",
        description="Processed transactions CSV used for offline feature builds.",
    )
    model_path: Path = Field(
        default=PROJECT_ROOT / "models",
        description="Directory holding the trained joblib artifacts.",
    )
    feature_store_path: Path = Field(
        default=PROJECT_ROOT / "feature_store" / "features.parquet",
        description="Precomputed customer feature table used at inference time.",
    )
    analytics_store_path: Path = Field(
        default=PROJECT_ROOT / "feature_store",
        description="Directory of precomputed dashboard aggregates.",
    )
    registry_path: Path = Field(
        default=PROJECT_ROOT / "models" / "model_registry.json",
        description="Model registry manifest.",
    )
    history_path: Path = Field(
        default=PROJECT_ROOT / "prediction_history" / "history.parquet",
        description="Append-only prediction history.",
    )

    live_orders_path: Path = Field(
        default=PROJECT_ROOT / "live_data" / "orders.db",
        description="Queue of incoming orders and the live features built from them.",
    )

    # --- Live orders --------------------------------------------------------
    orders_api_key: SecretStr | None = Field(
        default=None, min_length=16,
        description="Key senders must present. Order endpoints stay off without it.",
    )
    orders_database_url: SecretStr | None = Field(
        default=None,
        description="postgresql:// address of a shared order queue. SQLite is used without it.",
    )
    run_order_worker: bool = Field(
        default=True, description="Process orders inside the API. Turn off to run src.worker.",
    )
    max_waiting_orders: int = Field(default=10_000, ge=1)

    # --- API access ---------------------------------------------------------
    api_keys: SecretStr | None = Field(
        default=None,
        description="Who may call the API, as name:key,name:key. Open to anyone without it.",
    )
    api_key: SecretStr | None = Field(
        default=None, description="The key the dashboard sends. One of those in api_keys.",
    )
    rate_limit_per_minute: int = Field(default=300, ge=1)

    # --- Service ------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    api_base_url: str = Field(
        default="http://localhost:8000",
        description="Where the Streamlit dashboard reaches the API.",
    )
    request_timeout_seconds: float = 30.0

    # --- Observability ------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    # --- Behaviour ----------------------------------------------------------
    enable_prediction_history: bool = True
    high_churn_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    @field_validator("orders_api_key", "orders_database_url", "api_keys", "api_key", mode="before")
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        """Docker Compose passes an unset variable as an empty string."""
        return None if value == "" else value

    @field_validator("api_keys")
    @classmethod
    def _keys_are_usable(cls, value: SecretStr | None) -> SecretStr | None:
        """Fail at startup, not on the first request. The message must not repeat a key."""
        entries = [e.split(":", 1) for e in value.get_secret_value().split(",")] if value else []
        names = [entry[0].strip() for entry in entries]
        if any(len(e) != 2 or not e[0].strip() or len(e[1].strip()) < 16 for e in entries):
            raise ValueError("API_KEYS must look like name:key, with keys of 16 or more characters")
        if len(set(names)) != len(names):
            raise ValueError("API_KEYS uses the same name twice")
        return value

    @property
    def client_keys(self) -> dict[str, str]:
        """Client name to key. Empty when the API is open."""
        if self.api_keys is None:
            return {}
        entries = (entry.split(":", 1) for entry in self.api_keys.get_secret_value().split(","))
        return {name.strip(): key.strip() for name, key in entries}

    @field_validator(
        "data_path", "model_path", "feature_store_path",
        "analytics_store_path", "registry_path", "history_path", "live_orders_path",
    )
    @classmethod
    def _expand(cls, value: Path) -> Path:
        """Accept relative paths and ~ from the environment."""
        return Path(value).expanduser()

    @property
    def api_prefix(self) -> str:
        return f"/{self.api_version}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so settings are parsed once per process.

    FastAPI dependencies override this in tests via `app.dependency_overrides`.
    """
    return Settings()
