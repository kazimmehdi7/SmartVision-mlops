"""End-to-end check with real weights. Deselect with: pytest -m "not model"."""

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from smartvision.config import Settings
from smartvision.detector import Detector
from smartvision.embedder import FEATURE_SIZE, AppearanceEmbedder
from smartvision.pipeline import Pipeline

pytestmark = pytest.mark.model


def test_real_models_detect_and_track_people_and_a_bus():
    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    settings = Settings(_env_file=None)
    embedder = AppearanceEmbedder(device="cpu")
    pipeline = Pipeline(
        Detector(settings.weights, device="cpu"),
        embedder,
        settings,
        (frame.shape[1], frame.shape[0]),
    )
    original = frame.copy()
    for index in range(4):
        pipeline.process(frame, index / 10)

    np.testing.assert_array_equal(frame, original)  # the input is never drawn on
    counts = pipeline.summary()["current_counts"]
    assert counts["bus"] == 1
    assert counts["person"] >= 3


def test_embedder_handles_boxes_outside_the_frame():
    embedder = AppearanceEmbedder(device="cpu")
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    features = embedder.embed(frame, [(-50, -50, -10, -10), (90, 90, 200, 200), (500, 5, 600, 9)])
    assert features.shape == (3, FEATURE_SIZE)
    assert np.isfinite(features).all()
