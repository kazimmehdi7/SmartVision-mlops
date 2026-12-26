"""Appearance features for DeepSORT re-identification.

deep-sort-realtime ships an embedder, but it imports ``pkg_resources`` (removed from recent
setuptools), fails to load its own weights on PyTorch >= 2.6, and tracks gradients during
inference. This version reuses the same network and weights without those problems.
"""

from importlib.resources import files

import cv2
import numpy as np
import torch
from deep_sort_realtime.embedder.mobilenetv2_bottle import MobileNetV2_bottle

from smartvision.types import Box

# Smaller than the usual 224: about twice as fast, with identical track IDs on our test clips.
INPUT_SIZE = 128
FEATURE_SIZE = 1280
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AppearanceEmbedder:
    """Turns box crops into MobileNetV2 feature vectors. Safe to share between threads."""

    def __init__(self, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.isdigit():
            device = f"cuda:{device}"
        self.device = torch.device(device)
        weights = files("deep_sort_realtime") / "embedder/weights/mobilenetv2_bottleneck_wts.pt"
        # The file predates the zip format that weights_only=True needs. It comes from the
        # installed package, so it is exactly as trusted as the package's code.
        state = torch.load(str(weights), map_location="cpu", weights_only=False)
        self._model = MobileNetV2_bottle(input_size=INPUT_SIZE, width_mult=1.0)
        self._model.load_state_dict(state)
        self._model.eval().to(self.device)

    def embed(self, frame: np.ndarray, boxes: list[Box]) -> np.ndarray:
        """Return one feature row per box of a BGR frame."""
        if not boxes:
            return np.empty((0, FEATURE_SIZE), dtype=np.float32)
        batch = np.stack([self._preprocess(frame, box) for box in boxes])
        with torch.inference_mode():
            return self._model(torch.from_numpy(batch).to(self.device)).cpu().numpy()

    @staticmethod
    def _preprocess(frame: np.ndarray, box: Box) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (round(value) for value in box)
        # Clamp to the frame and keep at least one pixel so resize never sees an empty crop.
        x1, y1 = min(max(x1, 0), width - 1), min(max(y1, 0), height - 1)
        x2, y2 = min(max(x2, x1 + 1), width), min(max(y2, y1 + 1), height)
        crop = cv2.resize(frame[y1:y2, x1:x2], (INPUT_SIZE, INPUT_SIZE))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        return ((rgb - _MEAN) / _STD).transpose(2, 0, 1)
