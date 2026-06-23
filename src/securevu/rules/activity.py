"""Activity tracking: dwell time and line crossing."""

from __future__ import annotations

import time

import cv2
import numpy as np

from securevu.types import Detection, RuleEvent


def _iou(a: Detection, b: Detection) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    return inter / (area_a + area_b - inter + 1e-6)


def _centroid(det: Detection) -> tuple[float, float]:
    return ((det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2)


def _side_of_line(point: tuple[float, float], start: list[int], end: list[int]) -> float:
    return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])


class SimpleTracker:
    def __init__(self) -> None:
        self._tracks: dict[int, Detection] = {}
        self._next_id = 1

    def update(self, detections: list[Detection]) -> dict[int, Detection]:
        matched: set[int] = set()
        updated: dict[int, Detection] = {}
        for det in detections:
            best_id, best_iou = None, 0.3
            for tid, prev in self._tracks.items():
                if tid in matched:
                    continue
                score = _iou(det, prev)
                if score > best_iou:
                    best_iou = score
                    best_id = tid
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            matched.add(best_id)
            updated[best_id] = det
        self._tracks = updated
        return updated


class ActivityRules:
    def __init__(
        self,
        dwell_zones: list[dict],
        line_cross: list[dict],
        dwell_alert_seconds: float,
    ) -> None:
        self.dwell_zones = dwell_zones
        self.line_cross = line_cross
        self.dwell_alert_seconds = dwell_alert_seconds
        self.tracker = SimpleTracker()
        self._dwell_start: dict[tuple[int, str], float] = {}
        self._dwell_alerted: set[tuple[int, str]] = set()
        self._last_side: dict[tuple[int, str], float] = {}

    def evaluate(self, camera_id: str, persons: list[Detection]) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        tracks = self.tracker.update(persons)
        now = time.time()

        for track_id, det in tracks.items():
            cx, cy = _centroid(det)
            for zone in self.dwell_zones:
                name = zone.get("name", "dwell")
                points = zone.get("points", [])
                if len(points) < 3:
                    continue
                pts = np.array(points, dtype=np.int32)
                inside = cv2.pointPolygonTest(pts, (cx, cy), False) >= 0
                key = (track_id, name)
                if inside:
                    if key not in self._dwell_start:
                        self._dwell_start[key] = now
                    elapsed = now - self._dwell_start[key]
                    if elapsed >= self.dwell_alert_seconds and key not in self._dwell_alerted:
                        events.append(
                            RuleEvent(
                                type="loitering",
                                camera_id=camera_id,
                                metadata={
                                    "zone": name,
                                    "track_id": track_id,
                                    "dwell_seconds": round(elapsed, 1),
                                },
                            )
                        )
                        self._dwell_alerted.add(key)
                else:
                    self._dwell_start.pop(key, None)
                    self._dwell_alerted.discard(key)

            for line in self.line_cross:
                name = line.get("name", "line")
                start = line.get("start", [0, 0])
                end = line.get("end", [100, 100])
                side = _side_of_line((cx, cy), start, end)
                key = (track_id, name)
                prev = self._last_side.get(key)
                if prev is not None and prev * side < 0:
                    events.append(
                        RuleEvent(
                            type="line_cross",
                            camera_id=camera_id,
                            metadata={"line": name, "track_id": track_id},
                        )
                    )
                self._last_side[key] = side

        return events
