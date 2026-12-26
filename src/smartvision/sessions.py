"""Independent video sessions, so several clients can run different sources at once."""

import logging
import threading
import time
import uuid
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from smartvision import metrics
from smartvision.config import Settings
from smartvision.detector import Detector
from smartvision.pipeline import Pipeline
from smartvision.sources import SourceError, SourceKind, VideoSource
from smartvision.tracker import Embedder

logger = logging.getLogger(__name__)


class Status(StrEnum):
    READY = "ready"
    STREAMING = "streaming"
    FINISHED = "finished"
    FAILED = "failed"


class TooManySessions(RuntimeError):
    """Every session slot is taken by a running stream."""


class Session:
    """One video source with its own tracker and statistics."""

    def __init__(self, kind: SourceKind, uri: str = ""):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.status = Status.READY
        self.error: str | None = None
        self._uri = uri
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pipeline: Pipeline | None = None
        self._last_frame: np.ndarray | None = None
        self._summary: dict = {}

    def acquire(self) -> bool:
        """Reserve the session for one viewer. Pair every success with release()."""
        with self._lock:
            if self.status is Status.STREAMING or self._stop.is_set():
                return False
            self.status = Status.STREAMING
            self.error = None
        metrics.ACTIVE_STREAMS.inc()
        return True

    def release(self) -> None:
        with self._lock:
            if self.status is Status.STREAMING:  # interrupted, neither finished nor failed
                self.status = Status.READY
            closed = self._stop.is_set()
        metrics.ACTIVE_STREAMS.dec()
        if closed:
            self._delete_upload()

    def close(self) -> None:
        """Stop any running stream and delete the uploaded file once nothing is reading it."""
        with self._lock:
            self._stop.set()
            streaming = self.status is Status.STREAMING
        if not streaming:
            self._delete_upload()

    def _delete_upload(self) -> None:
        if self.kind is SourceKind.FILE:
            Path(self._uri).unlink(missing_ok=True)

    def frames(
        self, detector: Detector, embedder: Embedder, settings: Settings
    ) -> Iterator[np.ndarray]:
        """Process the source from the start, yielding annotated frames."""
        try:
            with VideoSource(self.kind, self._uri, settings.max_frame_width) as source:
                pipeline = None
                started = time.monotonic()
                for timestamp, frame in source:
                    if self._stop.is_set():
                        return
                    if pipeline is None:
                        size = (frame.shape[1], frame.shape[0])
                        pipeline = Pipeline(detector, embedder, settings, size)
                        self._pipeline = pipeline
                    annotated = pipeline.process(frame, timestamp)
                    self._last_frame = frame
                    self._summary = pipeline.summary()
                    yield annotated
                    if self.kind is SourceKind.FILE:
                        # Do not play files faster than real time on fast hardware.
                        self._stop.wait(max(0, started + timestamp - time.monotonic()))
            if pipeline is None:
                raise SourceError("The video contains no readable frames")
            self.status = Status.FINISHED
        except SourceError as error:
            logger.warning("Session %s: %s", self.id, error)
            self.error = str(error)
            self.status = Status.FAILED
        except Exception:
            logger.exception("Session %s failed", self.id)
            self.error = "Processing failed"
            self.status = Status.FAILED

    def summary(self) -> dict:
        return {"status": self.status, "error": self.error, **self._summary}

    def heatmap(self) -> np.ndarray | None:
        if self._pipeline is None or self._last_frame is None:
            return None
        return self._pipeline.analytics.heatmap_overlay(self._last_frame)


class SessionManager:
    """Registry with a fixed capacity; the oldest idle session makes room for a new one."""

    def __init__(self, max_sessions: int):
        self._max_sessions = max_sessions
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def add(self, session: Session) -> None:
        evicted = None
        with self._lock:
            if len(self._sessions) >= self._max_sessions:
                idle = (s for s in self._sessions.values() if s.status is not Status.STREAMING)
                evicted = next(idle, None)
                if evicted is None:
                    raise TooManySessions
                del self._sessions[evicted.id]
            self._sessions[session.id] = session
        if evicted:
            evicted.close()

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def remove(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.close()
        return True

    def close_all(self) -> None:
        for session_id in list(self._sessions):
            self.remove(session_id)


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
