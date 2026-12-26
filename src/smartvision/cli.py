"""Annotate a video file offline: smartvision input.mp4 output.mp4"""

import argparse
import json
from pathlib import Path

import cv2

from smartvision.config import get_settings
from smartvision.detector import Detector
from smartvision.embedder import AppearanceEmbedder
from smartvision.pipeline import Pipeline
from smartvision.sources import SourceError, SourceKind, VideoSource


def annotate(source_path: Path, output_path: Path, max_frames: int | None = None) -> dict:
    """Write an annotated copy of a video and return its analytics summary."""
    settings = get_settings()
    detector = Detector(settings.weights, settings.confidence, settings.image_size, settings.device)
    embedder = AppearanceEmbedder(settings.device)
    pipeline = writer = None
    with VideoSource(SourceKind.FILE, str(source_path), settings.max_frame_width) as source:
        try:
            for index, (timestamp, frame) in enumerate(source):
                if index == max_frames:
                    break
                if pipeline is None:
                    size = (frame.shape[1], frame.shape[0])
                    pipeline = Pipeline(detector, embedder, settings, size)
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_path), codec, source.fps, size)
                    if not writer.isOpened():
                        raise SourceError(f"Could not write {output_path}")
                writer.write(pipeline.process(frame, timestamp))
        finally:
            if writer is not None:
                writer.release()
    if pipeline is None:
        raise SourceError("The video contains no readable frames")
    return pipeline.summary()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args()
    try:
        print(json.dumps(annotate(args.input, args.output, args.max_frames), indent=2))
    except SourceError as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
