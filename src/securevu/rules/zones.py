"""Zone intrusion and region presence rules."""

from __future__ import annotations

import cv2
import numpy as np

from securevu.types import Detection, RuleEvent


def _foot_point(det: Detection) -> tuple[float, float]:
    return ((det.x1 + det.x2) / 2, float(det.y2))


def _centroid(det: Detection) -> tuple[float, float]:
    return ((det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2)


def _point_in_polygon(point: tuple[float, float], polygon: list[list[int]]) -> bool:
    if len(polygon) < 3:
        return False
    pts = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(pts, point, False) >= 0


class ZoneRules:
    def __init__(
        self,
        zones: list[dict],
        presence_regions: list[dict],
        zone_trigger_point: str = "foot",
    ) -> None:
        self.zones = zones
        self.presence_regions = presence_regions
        self._intrusion_point = _centroid if zone_trigger_point == "centroid" else _foot_point
        self._inside: dict[str, set[str]] = {}
        self._presence_active: dict[str, set[str]] = {}

    def evaluate(self, camera_id: str, persons: list[Detection]) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        key_prefix = camera_id
        inside_key = f"{key_prefix}:zones"
        if inside_key not in self._inside:
            self._inside[inside_key] = set()

        currently_inside: set[str] = set()
        for person in persons:
            point = self._intrusion_point(person)
            for zone in self.zones:
                name = zone.get("name", "zone")
                points = zone.get("points", [])
                if _point_in_polygon(point, points):
                    zone_id = f"{name}"
                    currently_inside.add(zone_id)
                    if zone_id not in self._inside[inside_key]:
                        events.append(
                            RuleEvent(
                                type="zone_intrusion",
                                camera_id=camera_id,
                                metadata={
                                    "zone": name,
                                    "bbox": [person.x1, person.y1, person.x2, person.y2],
                                    "confidence": person.confidence,
                                },
                            )
                        )

        self._inside[inside_key] = currently_inside

        presence_key = f"{key_prefix}:presence"
        if presence_key not in self._presence_active:
            self._presence_active[presence_key] = set()

        currently_present: set[str] = set()
        for region in self.presence_regions:
            name = region.get("name", "region")
            points = region.get("points", [])
            count = sum(1 for p in persons if _point_in_polygon(_foot_point(p), points))
            if count > 0:
                currently_present.add(name)
                if name not in self._presence_active[presence_key]:
                    events.append(
                        RuleEvent(
                            type="region_presence",
                            camera_id=camera_id,
                            metadata={
                                "region": name,
                                "person_count": count,
                            },
                        )
                    )

        self._presence_active[presence_key] = currently_present
        return events
