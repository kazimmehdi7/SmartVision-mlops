"""Detection, tracking, analytics and drawing for one video."""

import time
from collections import deque

import numpy as np

from smartvision import metrics
from smartvision.analytics import Analytics
from smartvision.config import Settings
from smartvision.detector import Detector
from smartvision.overlay import draw_overlay
from smartvision.tracker import Embedder, Tracker


class Pipeline:
    """Holds the state of a single video; the detector and embedder are shared."""

    def __init__(
        self,
        detector: Detector,
        embedder: Embedder,
        settings: Settings,
        frame_size: tuple[int, int],
    ):
        self._detector = detector
        self._tracker = Tracker(embedder, settings.track_max_age, settings.track_n_init)
        self.analytics = Analytics(*frame_size, line_position=settings.line_position)
        self.frames = 0
        self._ticks: deque[float] = deque(maxlen=30)

    @property
    def fps(self) -> float:
        """Processing speed over the last frames."""
        if len(self._ticks) < 2:
            return 0.0
        return (len(self._ticks) - 1) / (self._ticks[-1] - self._ticks[0])

    def process(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        """Process one BGR frame taken at ``timestamp`` seconds and return it annotated."""
        with metrics.STAGE_SECONDS.labels("detect").time():
            detections = self._detector.detect(frame)
        with metrics.STAGE_SECONDS.labels("track").time():
            tracks = self._tracker.update(detections, frame)
        with metrics.STAGE_SECONDS.labels("render").time():
            self.analytics.update(tracks, timestamp)
            annotated = draw_overlay(frame, tracks, self.analytics, self.fps)

        metrics.FRAMES.inc()
        for detection in detections:
            metrics.DETECTIONS.labels(detection.class_name).inc()
            metrics.CONFIDENCE.observe(detection.confidence)
        self.frames += 1
        self._ticks.append(time.perf_counter())
        return annotated

    def summary(self) -> dict:
        return {"fps": round(self.fps, 1), "frames": self.frames, **self.analytics.summary()}
