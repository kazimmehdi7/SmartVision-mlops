import numpy as np
import pytest

from smartvision.analytics import Analytics
from smartvision.types import Track


def track(y, track_id="1", name="car"):
    return Track(track_id, (90, y - 10, 110, y + 10), name)


@pytest.fixture
def analytics():
    return Analytics(width=200, height=200)  # counting line at y=100


@pytest.mark.parametrize(
    ("path", "down", "up"),
    [
        ([80, 120], 1, 0),
        ([120, 80], 0, 1),
        ([80, 100, 120], 1, 0),  # stopping on the line counts once
        ([80, 100, 80], 1, 1),  # touching the line and turning back cancels out
        ([80, 90, 95], 0, 0),
        ([120], 0, 0),  # first seen below the line is not a crossing
    ],
)
def test_line_crossing(analytics, path, down, up):
    for index, y in enumerate(path):
        analytics.update([track(y)], index / 10)
    assert (analytics.crossed_down, analytics.crossed_up) == (down, up)


def test_crossing_is_counted_across_a_short_gap(analytics):
    analytics.update([track(80)], 0.0)
    analytics.update([], 0.5)
    analytics.update([track(120)], 1.0)
    assert analytics.crossed_down == 1


def test_dwell_time_uses_video_time_and_survives_short_gaps(analytics):
    analytics.update([track(50)], 0.0)
    analytics.update([], 1.0)
    assert analytics.dwell_times() == {}
    analytics.update([track(50)], 2.0)
    assert analytics.dwell_times() == {"1": 2.0}


def test_state_is_dropped_after_a_long_absence(analytics):
    analytics.update([track(50)], 0.0)
    analytics.update([], 5.0)
    analytics.update([track(150)], 6.0)
    assert analytics.dwell_times() == {"1": 0.0}
    assert analytics.crossed_down == 0


def test_counts_are_per_frame_and_total_is_cumulative(analytics):
    analytics.update([track(50, "1"), track(50, "2"), track(50, "3", "person")], 0.0)
    assert analytics.summary()["current_counts"] == {"car": 2, "person": 1}
    analytics.update([track(50, "4")], 0.1)
    assert analytics.summary()["current_counts"] == {"car": 1}
    assert analytics.total_tracked == 4


def test_heatmap_brightens_where_objects_were(analytics):
    for index in range(5):
        analytics.update([track(50)], index)
    overlay = analytics.heatmap_overlay(np.zeros((200, 200, 3), dtype=np.uint8))
    assert overlay.shape == (200, 200, 3)
    assert overlay[50, 100].sum() > overlay[180, 20].sum()


def test_objects_outside_the_frame_do_not_crash(analytics):
    analytics.update([Track("1", (-80, -80, -40, -40), "car")], 0.0)
    analytics.update([Track("1", (900, 900, 950, 950), "car")], 0.1)
