"""Per-video statistics computed from tracked objects."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from smartvision.types import Track

HEATMAP_SCALE = 4  # accumulate at quarter resolution; it is blurry by nature
HEATMAP_RADIUS = 30


@dataclass(slots=True)
class _TrackState:
    first_seen: float
    last_seen: float
    below_line: bool


class Analytics:
    """Counts, line crossings, dwell times and an activity heatmap.

    Time comes from the caller as seconds in the video, so results do not depend on how fast
    the video is processed.
    """

    def __init__(
        self, width: int, height: int, line_position: float = 0.5, forget_after: float = 2.0
    ):
        """forget_after: seconds a track may be missing before its state is dropped."""
        self.line_y = int(height * line_position)
        self.crossed_up = 0
        self.crossed_down = 0
        self.counts: Counter[str] = Counter()
        self._forget_after = forget_after
        self._seen_ids: set[str] = set()
        self._states: dict[str, _TrackState] = {}
        self._visible: list[str] = []
        self._heat = np.zeros(
            (height // HEATMAP_SCALE + 1, width // HEATMAP_SCALE + 1), dtype=np.float32
        )

    def update(self, tracks: list[Track], timestamp: float) -> None:
        self.counts = Counter(track.class_name for track in tracks)
        self._visible = [track.track_id for track in tracks]
        self._seen_ids.update(self._visible)
        for track in tracks:
            self._update_track(track, timestamp)
            self._add_heat(track)
        self._states = {
            track_id: state
            for track_id, state in self._states.items()
            if timestamp - state.last_seen <= self._forget_after
        }

    def _update_track(self, track: Track, timestamp: float) -> None:
        below_line = track.center[1] >= self.line_y
        state = self._states.get(track.track_id)
        if state is None:
            self._states[track.track_id] = _TrackState(timestamp, timestamp, below_line)
            return
        if below_line and not state.below_line:
            self.crossed_down += 1
        elif state.below_line and not below_line:
            self.crossed_up += 1
        state.below_line = below_line
        state.last_seen = timestamp

    def _add_heat(self, track: Track) -> None:
        x, y = (value // HEATMAP_SCALE for value in track.center)
        radius = HEATMAP_RADIUS // HEATMAP_SCALE
        self._heat[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius] += 1

    @property
    def total_tracked(self) -> int:
        return len(self._seen_ids)

    def dwell_times(self) -> dict[str, float]:
        """Seconds each currently visible object has been tracked."""
        return {
            track_id: round(state.last_seen - state.first_seen, 1)
            for track_id in self._visible
            if (state := self._states.get(track_id))
        }

    def heatmap_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of the frame blended with the activity heatmap."""
        heat = cv2.GaussianBlur(self._heat, (0, 0), 3)
        heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat = cv2.resize(heat, (frame.shape[1], frame.shape[0]))
        return cv2.addWeighted(frame, 0.6, cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO), 0.4, 0)

    def summary(self) -> dict:
        return {
            "total_tracked": self.total_tracked,
            "current_counts": dict(self.counts),
            "line_cross_down": self.crossed_down,
            "line_cross_up": self.crossed_up,
            "dwell_times": self.dwell_times(),
        }
