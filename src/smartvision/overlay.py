"""Drawing of tracks and statistics onto video frames."""

import colorsys

import cv2
import numpy as np

from smartvision.analytics import Analytics
from smartvision.types import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 255, 255)
PANEL_WIDTH = 220
LINE_HEIGHT = 24


def track_color(track_id: str) -> tuple[int, int, int]:
    """Stable BGR colour per track; golden-ratio steps keep consecutive IDs distinct."""
    hue = int(track_id) * 0.618034 % 1
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
    return int(blue * 255), int(green * 255), int(red * 255)


def _draw_track(frame: np.ndarray, track: Track, dwell: float | None) -> None:
    x1, y1, x2, y2 = (int(value) for value in track.box)
    color = track_color(track.track_id)
    label = f"#{track.track_id} {track.class_name}"
    if dwell is not None:
        label += f" {dwell:.1f}s"
    (width, height), _ = cv2.getTextSize(label, FONT, 0.5, 1)
    top = max(y1, height + 8)  # keep the label inside the frame
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.rectangle(frame, (x1, top - height - 8), (x1 + width + 6, top), color, -1)
    cv2.putText(frame, label, (x1 + 3, top - 5), FONT, 0.5, BLACK, 1, cv2.LINE_AA)


def _draw_panel(frame: np.ndarray, lines: list[str]) -> None:
    left = max(frame.shape[1] - PANEL_WIDTH - 10, 0)
    bottom = min(10 + LINE_HEIGHT * len(lines) + 12, frame.shape[0])
    panel = frame[10:bottom, left : left + PANEL_WIDTH]
    panel[:] = panel // 4
    for row, text in enumerate(lines, start=1):
        position = (left + 12, 10 + LINE_HEIGHT * row)
        cv2.putText(frame, text, position, FONT, 0.55, WHITE, 1, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray, tracks: list[Track], analytics: Analytics, fps: float
) -> np.ndarray:
    """Return an annotated copy of the frame."""
    canvas = frame.copy()
    cv2.line(canvas, (0, analytics.line_y), (canvas.shape[1], analytics.line_y), YELLOW, 2)
    dwell_times = analytics.dwell_times()
    for track in tracks:
        _draw_track(canvas, track, dwell_times.get(track.track_id))
    _draw_panel(
        canvas,
        [
            f"FPS: {fps:.1f}",
            f"Unique objects: {analytics.total_tracked}",
            f"Down: {analytics.crossed_down}  Up: {analytics.crossed_up}",
            *(f"{name}: {count}" for name, count in analytics.counts.most_common(5)),
        ],
    )
    return canvas
