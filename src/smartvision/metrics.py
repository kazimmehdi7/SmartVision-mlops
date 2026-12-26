"""Prometheus metrics exposed at /metrics."""

from prometheus_client import Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5)

STAGE_SECONDS = Histogram(
    "smartvision_stage_seconds",
    "Time spent per frame in each pipeline stage",
    ["stage"],
    buckets=_LATENCY_BUCKETS,
)
FRAMES = Counter("smartvision_frames", "Frames processed")
DETECTIONS = Counter("smartvision_detections", "Objects detected", ["class_name"])
CONFIDENCE = Histogram(
    "smartvision_detection_confidence",
    "Detection confidence; a shift over time hints at data drift",
    buckets=[step / 20 for step in range(1, 21)],
)
ACTIVE_STREAMS = Gauge("smartvision_active_streams", "Streams being processed")
