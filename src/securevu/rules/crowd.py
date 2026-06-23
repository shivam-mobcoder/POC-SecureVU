"""Crowd counting via person detections in ROI."""

from __future__ import annotations

import cv2
import numpy as np

from securevu.types import Detection, RuleEvent


class CrowdRules:
    def __init__(
        self,
        crowd_roi: dict | None,
        threshold: int,
        confirm_ticks: int = 1,
    ) -> None:
        self.points = (crowd_roi or {}).get("points", [])
        self.threshold = threshold
        self.confirm_ticks = max(1, int(confirm_ticks))
        self._alert_active = False
        self._above_threshold_ticks = 0

    def evaluate(self, camera_id: str, persons: list[Detection]) -> list[RuleEvent]:
        if len(self.points) < 3:
            return []

        pts = np.array(self.points, dtype=np.int32)
        count = 0
        for person in persons:
            cx = (person.x1 + person.x2) / 2
            cy = (person.y1 + person.y2) / 2
            if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0:
                count += 1

        events: list[RuleEvent] = []
        if count >= self.threshold:
            self._above_threshold_ticks += 1
            if self._above_threshold_ticks >= self.confirm_ticks:
                if not self._alert_active:
                    events.append(
                        RuleEvent(
                            type="crowd_threshold",
                            camera_id=camera_id,
                            metadata={
                                "person_count": count,
                                "threshold": self.threshold,
                                "confirm_ticks": self._above_threshold_ticks,
                            },
                        )
                    )
                self._alert_active = True
        else:
            self._above_threshold_ticks = 0
            self._alert_active = False
        return events
