import numpy as np

from smartvision.tracker import Tracker
from smartvision.types import Detection

FRAME = np.zeros((240, 320, 3), dtype=np.uint8)


def car(x):
    return Detection((x, 50.0, x + 40.0, 90.0), 2, "car", 0.9)


def test_track_is_confirmed_after_n_init_and_keeps_its_id(embedder):
    tracker = Tracker(embedder, n_init=3)
    results = [tracker.update([car(10.0 + 3 * step)], FRAME) for step in range(10)]
    assert results[0] == []
    ids = {track.track_id for tracks in results for track in tracks}
    assert len(ids) == 1
    assert results[-1][0].class_name == "car"


def test_box_is_converted_back_to_corners(embedder):
    tracker = Tracker(embedder, n_init=1)
    for _ in range(5):
        tracks = tracker.update([car(10.0)], FRAME)
    np.testing.assert_allclose(tracks[0].box, (10, 50, 50, 90), atol=1)


def test_missing_object_is_hidden_then_recovers_the_same_id(embedder):
    tracker = Tracker(embedder, max_age=10, n_init=1)
    for _ in range(3):
        before = tracker.update([car(10.0)], FRAME)
    assert tracker.update([], FRAME) == []
    after = tracker.update([car(10.0)], FRAME)
    assert after[0].track_id == before[0].track_id


def test_tracks_expire_on_empty_frames(embedder):
    tracker = Tracker(embedder, max_age=3, n_init=1)
    for _ in range(3):
        before = tracker.update([car(10.0)], FRAME)
    for _ in range(5):
        tracker.update([], FRAME)
    for _ in range(3):
        after = tracker.update([car(10.0)], FRAME)
    assert after[0].track_id != before[0].track_id


def test_degenerate_boxes_are_ignored(embedder):
    flat = Detection((10.0, 10.0, 10.0, 50.0), 2, "car", 0.9)
    assert Tracker(embedder).update([flat], FRAME) == []
