"""Time each pipeline stage on a video and print a Markdown table.

python scripts/benchmark.py clip.mp4 --weights models/yolov8n.pt models/yolov8n.onnx

Missing .onnx files are exported from the .pt file of the same name.
"""

import argparse
import statistics
import time
from itertools import islice
from pathlib import Path

from ultralytics import YOLO

from smartvision.analytics import Analytics
from smartvision.config import Settings
from smartvision.detector import Detector
from smartvision.embedder import AppearanceEmbedder
from smartvision.overlay import draw_overlay
from smartvision.sessions import encode_jpeg
from smartvision.sources import SourceKind, VideoSource
from smartvision.tracker import Tracker

WARMUP = 5
STAGES = ("detect", "track", "render")


def export_onnx(path: Path) -> None:
    # Dynamic axes let 16:9 frames run at 384x640 instead of a padded 640x640.
    YOLO(path.with_suffix(".pt")).export(format="onnx", dynamic=True, simplify=True)


def benchmark(weights: str, frames: list, settings: Settings) -> dict[str, float]:
    """Return the median milliseconds per stage, excluding video decoding."""
    detector = Detector(weights, settings.confidence, settings.image_size, settings.device)
    tracker = Tracker(AppearanceEmbedder(settings.device))
    height, width = frames[0][1].shape[:2]
    analytics = Analytics(width, height)
    samples = {stage: [] for stage in STAGES}
    for timestamp, frame in frames:
        ticks = [time.perf_counter()]
        detections = detector.detect(frame)
        ticks.append(time.perf_counter())
        tracks = tracker.update(detections, frame)
        ticks.append(time.perf_counter())
        analytics.update(tracks, timestamp)
        encode_jpeg(draw_overlay(frame, tracks, analytics, 0), settings.jpeg_quality)
        ticks.append(time.perf_counter())
        for stage, start, end in zip(STAGES, ticks, ticks[1:], strict=False):
            samples[stage].append((end - start) * 1000)
    return {stage: statistics.median(values[WARMUP:]) for stage, values in samples.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", nargs="+", default=["models/yolov8n.pt"])
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()

    settings = Settings()
    with VideoSource(SourceKind.FILE, str(args.video), settings.max_frame_width) as source:
        frames = list(islice(source, args.frames + WARMUP))

    rows = []
    for weights in args.weights:
        path = Path(weights)
        if path.suffix == ".onnx" and not path.exists():
            export_onnx(path)
        stages = benchmark(weights, frames, settings)
        total = sum(stages.values())
        values = " | ".join(f"{stages[stage]:.1f}" for stage in STAGES)
        rows.append(f"| {path.name} | {values} | {total:.1f} | {1000 / total:.1f} |")

    print("\n| Model | Detect (ms) | Track (ms) | Render + JPEG (ms) | Total (ms) | FPS |")
    print("|---|---:|---:|---:|---:|---:|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
