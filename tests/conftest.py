import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from smartvision.api import create_app
from smartvision.config import Settings
from smartvision.types import Detection

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 100, 20


class FakeDetector:
    """Reports one car moving down the frame, and records what it was given."""

    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        y = 40 + self.calls * 8
        self.calls += 1
        return [Detection((100.0, y, 160.0, y + 40.0), 2, "car", 0.9)]


class FakeEmbedder:
    """Gives every crop the same appearance and keeps the frames it saw."""

    def __init__(self):
        self.frames = []

    def embed(self, frame, boxes):
        self.frames.append(frame.copy())
        return np.ones((len(boxes), 8), dtype=np.float32)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, upload_dir=tmp_path / "uploads", max_upload_mb=1)


@pytest.fixture
def app(settings, embedder):
    return create_app(settings, FakeDetector(), embedder)


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


@pytest.fixture
def video(tmp_path):
    """A short clip of a plain grey background."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    for _ in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8))
    writer.release()
    return path
