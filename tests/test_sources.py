import socket

import numpy as np
import pytest

from smartvision.sources import (
    SourceError,
    SourceKind,
    VideoSource,
    fit_width,
    validate_camera_url,
)


@pytest.mark.parametrize(
    "url", ["http://192.168.0.105:8080/video", "rtsp://10.0.0.2/live?a=1&b=2", "https://8.8.8.8/v"]
)
def test_camera_urls_accepted(url):
    assert validate_camera_url(f" {url} ") == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "192.168.0.5:8080",
        "file:///etc/passwd",
        "ftp://192.168.0.5/video",
        "http://127.0.0.1:8000/health",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://0.0.0.0/",
        "http://169.254.169.254/latest/meta-data",
        "http://192.168.0.5:99999/video",
    ],
)
def test_camera_urls_rejected(url):
    with pytest.raises(ValueError):
        validate_camera_url(url)


def test_hostname_resolving_to_loopback_is_rejected(monkeypatch):
    info = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_: [info])
    with pytest.raises(ValueError, match="not allowed"):
        validate_camera_url("http://camera.example/video")


def test_fit_width_keeps_aspect_ratio_and_never_enlarges():
    portrait = np.zeros((1920, 1080, 3), dtype=np.uint8)
    assert fit_width(portrait, 540).shape == (960, 540, 3)
    assert fit_width(portrait, 2000) is portrait


def test_file_timestamps_follow_the_video_clock(video):
    with VideoSource(SourceKind.FILE, str(video)) as source:
        timestamps = [timestamp for timestamp, _ in source]
    assert len(timestamps) == 20
    assert timestamps[-1] == pytest.approx(0.19)


def test_unreadable_file_raises(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(SourceError):
        VideoSource(SourceKind.FILE, str(broken))
