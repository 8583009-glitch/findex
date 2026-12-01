"""Configuration from the environment (12-factor): the same image runs in dev and prod.

    INDEX_PATH=/data/index.bin LOG_LEVEL=info findex serve

Values come from environment variables (case-insensitive) or a local ``.env`` file; nothing
environment-specific lives in the code.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    index_path: Path = Field(default=Path("index.bin"), description="saved findex index")
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    max_k: int = Field(default=50, ge=1, le=1000, description="upper bound for ?k=")
    model_dir: Path = Field(
        default=Path("models/all-MiniLM-L6-v2"), description="MiniLM ONNX model + vocab.txt"
    )
    # Experiment switch for Lab 7 M2 only: serve /search from an `async def` route that runs
    # the CPU-bound search directly on the event loop. The default (False) is the plain `def`
    # route, which FastAPI runs in a worker thread and therefore never blocks the loop.
    async_search: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
