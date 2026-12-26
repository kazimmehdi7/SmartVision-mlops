"""DeepSORT multi-object tracking."""

from typing import Protocol

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from smartvision.types import Box, Detection, Track


class Embedder(Protocol):
    def embed(self, frame: np.ndarray, boxes: list[Box]) -> np.ndarray: ...


class Tracker:
    """Gives each object an ID that persists across frames. Use one instance per video."""

    def __init__(self, embedder: Embedder, max_age: int = 30, n_init: int = 3):
        """
        max_age: frames a lost track is kept for possible re-identification.
        n_init: consecutive detections needed before a track is reported.
        """
        self._embedder = embedder
        self._deepsort = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_cosine_distance=0.3,
            nn_budget=100,  # bound the per-track feature gallery on long streams
            embedder=None,
        )

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[Track]:
        """Advance one frame. Call this even with no detections so lost tracks can expire.

        ``frame`` must be the clean image: overlays would leak into the appearance features.
        """
        detections = [d for d in detections if d.box[2] > d.box[0] and d.box[3] > d.box[1]]
        inputs = [
            ([x1, y1, x2 - x1, y2 - y1], d.confidence, d.class_name)
            for d in detections
            for x1, y1, x2, y2 in (d.box,)
        ]
        embeds = self._embedder.embed(frame, [d.box for d in detections])
        return [
            Track(str(track.track_id), tuple(track.to_ltrb().tolist()), track.get_det_class())
            for track in self._deepsort.update_tracks(inputs, embeds=embeds)
            # Hide tracks that are only being predicted; they reappear if matched again.
            if track.is_confirmed() and track.time_since_update == 0
        ]
