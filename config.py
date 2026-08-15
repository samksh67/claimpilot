"""Runtime configuration loaded from the environment.

Keys and paths come from `.env` (see `.env.example`); nothing secret is hardcoded.
Adjudication thresholds live here too so the routing rule has one source of truth.

Use `get_settings()` rather than instantiating `Settings` directly — it is cached, so
every agent in a run sees the same object.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The repo root, so relative paths in `.env` resolve the same way no matter where the
# process was started from.
ROOT_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Everything ClaimPilot reads from the environment, validated once at startup."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Anthropic ---
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    text_model: str = Field(default="claude-sonnet-5", alias="CLAIMPILOT_TEXT_MODEL")
    vision_model: str = Field(default="claude-sonnet-5", alias="CLAIMPILOT_VISION_MODEL")
    # The SDK retries these itself, with backoff, before the agents see a failure. The
    # agents' own two attempts are for a model that answered badly, which is a different
    # problem and does not deserve a retry budget spent on dropped connections.
    max_retries: int = Field(default=5, ge=0, alias="CLAIMPILOT_MAX_RETRIES")
    request_timeout_s: float = Field(default=120.0, gt=0, alias="CLAIMPILOT_REQUEST_TIMEOUT")

    # --- Tracing ---
    # `langfuse` traces to Langfuse and mirrors to logs/; `json` writes logs/ only; `off`
    # disables tracing. Langfuse degrades to `json` on its own when the keys do not work.
    tracing: str = Field(default="json", alias="CLAIMPILOT_TRACING")
    langfuse_public_key: SecretStr | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_HOST")

    # --- Local stores ---
    db_path: Path = Field(default=Path("data/claimpilot.db"), alias="CLAIMPILOT_DB_PATH")
    chroma_path: Path = Field(default=Path("data/chroma"), alias="CLAIMPILOT_CHROMA_PATH")
    policy_dir: Path = Field(default=Path("data/policies"), alias="CLAIMPILOT_POLICY_DIR")
    policy_collection: str = Field(default="policy_clauses", alias="CLAIMPILOT_POLICY_COLLECTION")

    # --- Adjudication thresholds (see the routing rule in CLAUDE.md) ---
    min_confidence: float = Field(default=0.75, ge=0, le=1, alias="CLAIMPILOT_MIN_CONFIDENCE")
    max_auto_payout_usd: float = Field(default=5000.0, ge=0, alias="CLAIMPILOT_MAX_AUTO_PAYOUT")
    max_fraud_score: int = Field(default=40, ge=0, le=100, alias="CLAIMPILOT_MAX_FRAUD_SCORE")

    @property
    def tracing_mode(self) -> str:
        """The tracing backend, with any inline `#` comment from `.env` stripped off."""
        return self.tracing.split("#", 1)[0].strip().lower()

    def resolve(self, path: Path) -> Path:
        """Make a configured path absolute, relative to the repo root.

        Args:
            path: A path from settings, which may be relative.

        Returns:
            The absolute path.
        """
        return path if path.is_absolute() else ROOT_DIR / path

    @property
    def policy_dir_path(self) -> Path:
        """Absolute path to the synthetic policy documents."""
        return self.resolve(self.policy_dir)

    @property
    def chroma_dir_path(self) -> Path:
        """Absolute path to the persistent ChromaDB directory."""
        return self.resolve(self.chroma_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, reading `.env` on first call."""
    return Settings()
