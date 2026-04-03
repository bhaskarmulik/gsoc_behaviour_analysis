from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv

from gsoc_backend.constants import DEFAULT_KEYWORDS, DEFAULT_SUBREDDITS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"


@dataclass(frozen=True)
class Settings:
    app_name: str
    environment: str
    database_url: str
    redis_url: str
    jina_api_key: str | None
    jina_model: str
    jina_task: str
    embedding_batch_size: int
    embedding_concurrency: int
    scoring_version: str
    risk_threshold_high: float
    risk_threshold_low: float
    sim_diff_path: Path
    reddit_client_id: str | None
    reddit_client_secret: str | None
    reddit_user_agent: str | None
    reddit_username: str | None
    reddit_password: str | None
    default_subreddits: tuple[str, ...]
    default_keywords: tuple[str, ...]
    celery_task_always_eager: bool


def _load_env() -> None:
    for candidate in (PROJECT_ROOT / ".env", PROJECT_ROOT / "src" / "task2" / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_env()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    return Settings(
        app_name=os.getenv("APP_NAME", "gsoc-backend"),
        environment=os.getenv("APP_ENV", "development"),
        database_url=os.getenv("DATABASE_URL", "sqlite+pysqlite:///./gsoc.db"),
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        jina_api_key=os.getenv("JINA_API_KEY"),
        jina_model=os.getenv("JINA_MODEL", "jina-embeddings-v3"),
        jina_task=os.getenv("JINA_TASK", "classification"),
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
        embedding_concurrency=int(os.getenv("EMBEDDING_CONCURRENCY", "4")),
        scoring_version=os.getenv("SCORING_VERSION", "v1"),
        risk_threshold_high=float(os.getenv("RISK_THRESHOLD_HIGH", "5")),
        risk_threshold_low=float(os.getenv("RISK_THRESHOLD_LOW", "1.8")),
        sim_diff_path=Path(os.getenv("SIM_DIFF_PATH", str(ARTIFACTS_DIR / "sim_diff.npy"))),
        reddit_client_id=os.getenv("REDDIT_CLIENT_ID"),
        reddit_client_secret=os.getenv("REDDIT_SECRET_KEY"),
        reddit_user_agent=os.getenv("REDDIT_USER_AGENT"),
        reddit_username=os.getenv("REDDIT_USERNAME"),
        reddit_password=os.getenv("REDDIT_PASSWORD"),
        default_subreddits=tuple(DEFAULT_SUBREDDITS),
        default_keywords=tuple(DEFAULT_KEYWORDS),
        celery_task_always_eager=os.getenv("CELERY_TASK_ALWAYS_EAGER", "false").lower() == "true",
    )

