"""Plain data objects passed between pipeline stages."""

from dataclasses import dataclass

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    class_id: int
    class_name: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Track:
    track_id: str
    box: Box
    class_name: str

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return int((x1 + x2) / 2), int((y1 + y2) / 2)
