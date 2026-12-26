"""Runtime settings, overridable with SMARTVISION_* environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMARTVISION_", env_file=".env", extra="ignore")

    # Detection
    weights: str = "models/yolov8n.pt"  # .pt or exported .onnx
    confidence: float = Field(0.5, gt=0, lt=1)
    image_size: int = Field(640, ge=160, multiple_of=32)
    device: str | None = None  # None lets PyTorch choose, e.g. "cpu" or "0"

    # Tracking
    track_max_age: int = Field(30, ge=1)
    track_n_init: int = Field(3, ge=1)

    # Streaming
    max_frame_width: int = Field(1280, ge=160)
    jpeg_quality: int = Field(80, ge=1, le=100)
    line_position: float = Field(0.5, gt=0, lt=1)  # fraction of frame height

    # Service
    upload_dir: Path = Path("uploads")
    max_upload_mb: int = Field(200, ge=1)
    max_sessions: int = Field(8, ge=1)
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
