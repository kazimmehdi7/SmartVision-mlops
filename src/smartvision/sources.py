"""Video input: files, local webcams and network cameras."""

import ipaddress
import logging
import socket
import time
from collections.abc import Iterator
from enum import StrEnum
from urllib.parse import urlsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FPS = 25.0
OPEN_TIMEOUT_MS = 5000
MAX_READ_FAILURES = 30


class SourceKind(StrEnum):
    FILE = "file"
    WEBCAM = "webcam"
    IP_CAMERA = "ip_camera"


class SourceError(RuntimeError):
    """A video source could not be opened or stopped delivering frames."""


def validate_camera_url(url: str) -> str:
    """Reject URLs that are not plausible cameras. Raises ValueError.

    Private LAN addresses are allowed because that is where phone cameras live. Loopback and
    link-local addresses are refused because they reach this server and cloud metadata.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in {"http", "https", "rtsp"} or not parts.hostname:
        raise ValueError("Use a full http://, https:// or rtsp:// camera URL")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port)
    except (OSError, UnicodeError) as error:
        raise ValueError("Camera host could not be resolved") from error
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if (
            address.is_loopback
            or address.is_link_local
            or address.is_multicast
            or address.is_unspecified
        ):
            raise ValueError("That camera address is not allowed")
    return url.strip()


def fit_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Shrink a frame to max_width, keeping its aspect ratio."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    size = (max_width, round(height * max_width / width))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class VideoSource:
    """Iterates over (timestamp, frame) pairs. Use as a context manager."""

    def __init__(self, kind: SourceKind, uri: str = "", max_width: int = 1280):
        self.kind = kind
        self._max_width = max_width
        if kind is SourceKind.WEBCAM:
            self._capture = cv2.VideoCapture(0)
        elif kind is SourceKind.IP_CAMERA:
            timeouts = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                OPEN_TIMEOUT_MS,
            ]
            self._capture = cv2.VideoCapture(uri, cv2.CAP_FFMPEG, timeouts)
        else:
            self._capture = cv2.VideoCapture(uri)
        if not self._capture.isOpened():
            self._capture.release()
            raise SourceError(f"Could not open the {kind.replace('_', ' ')}")
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 0 < fps <= 240 else DEFAULT_FPS

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *_: object) -> None:
        self._capture.release()

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        if self.kind is SourceKind.FILE:
            yield from self._read_file()
        else:
            yield from self._read_camera()

    def _read_file(self) -> Iterator[tuple[float, np.ndarray]]:
        index = 0
        while True:
            ok, frame = self._capture.read()
            if not ok:
                return
            yield index / self.fps, fit_width(frame, self._max_width)
            index += 1

    def _read_camera(self) -> Iterator[tuple[float, np.ndarray]]:
        start = time.monotonic()
        failures = 0
        while failures < MAX_READ_FAILURES:
            ok, frame = self._capture.read()
            if ok:
                failures = 0
                yield time.monotonic() - start, fit_width(frame, self._max_width)
            else:
                failures += 1
                time.sleep(0.1)
        raise SourceError("The camera stopped sending frames")
