"""YOLOv8 object detection."""

import logging
import threading

import numpy as np
from ultralytics import YOLO

from smartvision.types import Detection

logger = logging.getLogger(__name__)


class Detector:
    """Thread-safe wrapper around one YOLO model, shared by every video session."""

    def __init__(
        self,
        weights: str = "models/yolov8n.pt",
        confidence: float = 0.5,
        image_size: int = 640,
        device: str | None = None,
    ):
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self._lock = threading.Lock()  # Ultralytics predictors keep per-call state
        self._model = YOLO(weights, task="detect")
        self.detect(np.zeros((image_size, image_size, 3), dtype=np.uint8))  # warm-up
        logger.info("Loaded detector %s", weights)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return the objects found in a BGR frame. The frame is not modified."""
        with self._lock:
            result = self._model.predict(
                frame,
                conf=self.confidence,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )[0]
        boxes = result.boxes
        return [
            Detection(tuple(box), int(class_id), result.names[int(class_id)], float(confidence))
            for box, class_id, confidence in zip(
                boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True
            )
        ]
