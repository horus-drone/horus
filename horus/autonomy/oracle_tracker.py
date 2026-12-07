"""Track GTA entities using only the game data for the matching camera image."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from horus.perception.oracle import OracleFeed

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class OracleCandidate:
    entity_id: int
    class_name: str
    bbox_norm: Box
    bbox_xyxy: Box
    distance_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.entity_id,
            "track_id": self.entity_id,
            "class_name": self.class_name,
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "bbox": [round(v, 1) for v in self.bbox_xyxy],
            "distance_m": self.distance_m,
            "confidence": 1.0,
        }


@dataclass(frozen=True, slots=True)
class OracleStep:
    entity_id: int | None
    bbox_xyxy: Box | None = None
    distance_m: float | None = None

    @property
    def visible(self) -> bool:
        return self.bbox_xyxy is not None

    @property
    def tracking_score(self) -> float:
        return float(self.visible)


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _iou(a: Box, b: Box) -> float:
    intersection = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return intersection / (_area(a) + _area(b) - intersection) if intersection > 0 else 0.0


class OracleTracker:
    def __init__(self, feed: OracleFeed) -> None:
        self._feed = feed
        self.entity_id: int | None = None

    def candidates(self, game_frame: int | None, width: int, height: int) -> tuple[OracleCandidate, ...]:
        if game_frame is None:
            return ()
        frame = self._feed.frame(game_frame)
        if frame is None or frame.game_frame != game_frame:
            return ()
        candidates = []
        for obj in frame.objects:
            if not obj.seen:
                continue   # blocked from the camera: not a candidate
            x1, y1, x2, y2 = obj.bbox
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                continue
            nx1 = max(0.0, x1 / frame.width)
            ny1 = max(0.0, y1 / frame.height)
            nx2 = min(1.0, x2 / frame.width)
            ny2 = min(1.0, y2 / frame.height)
            box = (nx1, ny1, nx2, ny2)
            if _area(box) > 0:
                candidates.append(OracleCandidate(
                    obj.entity_id, obj.class_name, box,
                    (nx1 * width, ny1 * height, nx2 * width, ny2 * height), obj.distance_m,
                ))
        return tuple(candidates)

    def reset(self) -> None:
        self.entity_id = None
        if hasattr(self._feed, "set_tracked"):
            self._feed.set_tracked(())

    def init_track(
        self,
        candidates: tuple[OracleCandidate, ...],
        *,
        point_norm: tuple[float, float] | None = None,
        bbox_norm: Box | None = None,
        candidate_id: int | None = None,
    ) -> OracleStep:
        if candidate_id is not None:
            match = next((c for c in candidates if c.entity_id == candidate_id), None)
        elif bbox_norm is not None:
            score, match = max(
                ((_iou(bbox_norm, c.bbox_norm), c) for c in candidates),
                key=lambda item: item[0], default=(0.0, None),
            )
            if score <= 0.0:
                match = None
        elif point_norm is not None:
            x, y = point_norm
            match = min(
                (c for c in candidates if c.bbox_norm[0] <= x <= c.bbox_norm[2]
                 and c.bbox_norm[1] <= y <= c.bbox_norm[3]),
                key=lambda c: _area(c.bbox_norm), default=None,
            )
        else:
            match = None
        self.entity_id = match.entity_id if match else None
        if hasattr(self._feed, "set_tracked"):
            self._feed.set_tracked(() if self.entity_id is None else (self.entity_id,))
        return OracleStep(match.entity_id, match.bbox_xyxy, match.distance_m) if match else OracleStep(None)

    def track_frame(self, candidates: tuple[OracleCandidate, ...]) -> OracleStep:
        for candidate in candidates:
            if candidate.entity_id == self.entity_id:
                return OracleStep(candidate.entity_id, candidate.bbox_xyxy, candidate.distance_m)
        return OracleStep(self.entity_id)
