import cv2
import numpy as np
import pytest

from smartvision.sessions import Session, SessionManager, Status, TooManySessions
from smartvision.sources import SourceKind


def upload(client, path, name="clip.mp4"):
    with path.open("rb") as file:
        return client.post("/api/sessions/upload", files={"file": (name, file)})


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_full_session(client, video, settings, embedder):
    created = upload(client, video)
    assert created.status_code == 201
    base = f"/api/sessions/{created.json()['session_id']}"
    assert client.get(f"{base}/analytics").json()["status"] == "ready"
    assert client.get(f"{base}/heatmap").status_code == 404

    stream = client.get(f"{base}/stream")
    assert stream.headers["content-type"].startswith("multipart/x-mixed-replace")
    parts = stream.content.split(b"--frame\r\n")[1:]
    assert len(parts) == 20
    jpeg = parts[-1].split(b"\r\n\r\n", 1)[1]
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape == (240, 320, 3)

    summary = client.get(f"{base}/analytics").json()
    assert summary["status"] == "finished"
    assert summary["frames"] == 20
    assert summary["total_tracked"] == 1
    assert summary["line_cross_down"] == 1
    assert client.get(f"{base}/heatmap").headers["content-type"] == "image/jpeg"

    # The tracker must see clean frames: overlays would show up as strong colours.
    assert all(np.ptp(frame) < 10 for frame in embedder.frames)

    assert client.delete(base).status_code == 204
    assert client.get(f"{base}/analytics").status_code == 404
    assert list(settings.upload_dir.iterdir()) == []


def test_replay_starts_with_fresh_statistics(client, video):
    base = f"/api/sessions/{upload(client, video).json()['session_id']}"
    for _ in range(2):
        client.get(f"{base}/stream")
        assert client.get(f"{base}/analytics").json()["frames"] == 20


def test_client_filename_cannot_escape_the_upload_folder(client, video, settings):
    assert upload(client, video, "../../evil.mp4").status_code == 201
    (saved,) = settings.upload_dir.iterdir()
    assert "evil" not in saved.name
    assert not (settings.upload_dir.parent.parent / "evil.mp4").exists()


def test_upload_rejects_other_file_types(client, video):
    assert upload(client, video, "notes.txt").status_code == 415


def test_oversized_upload_is_rejected_and_removed(client, tmp_path, settings):
    big = tmp_path / "big.mp4"
    big.write_bytes(b"0" * (1024 * 1024 + 1))
    assert upload(client, big).status_code == 413
    assert list(settings.upload_dir.iterdir()) == []


def test_unreadable_video_is_reported(client, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    base = f"/api/sessions/{upload(client, broken).json()['session_id']}"
    assert client.get(f"{base}/stream").content == b""
    summary = client.get(f"{base}/analytics").json()
    assert summary["status"] == "failed"
    assert "Could not open" in summary["error"]


def test_camera_url_is_validated(client):
    ok = client.post("/api/sessions/camera", json={"url": "http://192.168.0.5:8080/video"})
    assert ok.status_code == 201
    bad = client.post("/api/sessions/camera", json={"url": "http://169.254.169.254/"})
    assert bad.status_code == 422


def test_second_viewer_is_refused(client, app, video):
    session_id = upload(client, video).json()["session_id"]
    session = app.state.sessions.get(session_id)
    assert session.acquire()
    assert client.get(f"/api/sessions/{session_id}/stream").status_code == 409
    session.release()


def test_metrics_are_exported(client, video):
    session_id = upload(client, video).json()["session_id"]
    client.get(f"/api/sessions/{session_id}/stream")
    body = client.get("/metrics").text
    assert 'smartvision_detections_total{class_name="car"}' in body
    assert "smartvision_active_streams 0.0" in body


def test_cors_only_allows_configured_origins(client):
    allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    refused = client.get("/health", headers={"Origin": "https://evil.example"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in refused.headers


def test_unknown_session(client):
    assert client.get("/api/sessions/nope/stream").status_code == 404
    assert client.delete("/api/sessions/nope").status_code == 404


def test_manager_evicts_idle_sessions_but_never_running_ones(tmp_path):
    uploads = [tmp_path / name for name in ("a.mp4", "b.mp4")]
    for path in uploads:
        path.touch()
    first, second = (Session(SourceKind.FILE, str(path)) for path in uploads)
    manager = SessionManager(max_sessions=2)
    manager.add(first)
    manager.add(second)
    assert first.acquire()

    third = Session(SourceKind.WEBCAM)
    manager.add(third)
    assert manager.get(second.id) is None
    assert not uploads[1].exists()

    assert third.acquire()
    with pytest.raises(TooManySessions):
        manager.add(Session(SourceKind.WEBCAM))
    first.release()
    third.release()


def test_closing_a_running_session_keeps_the_file_until_release(tmp_path):
    path = tmp_path / "a.mp4"
    path.touch()
    session = Session(SourceKind.FILE, str(path))
    session.acquire()
    session.close()
    assert path.exists()
    session.release()
    assert not path.exists()
    assert session.status is Status.READY
    assert not session.acquire()
