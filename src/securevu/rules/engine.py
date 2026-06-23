"""Combined rule engine."""

from __future__ import annotations

import time
from typing import Any

from securevu.rules.activity import ActivityRules
from securevu.rules.crowd import CrowdRules
from securevu.rules.zones import ZoneRules
from securevu.types import Detection, RuleEvent


class RuleEngine:
    def __init__(self, camera_config: dict[str, Any], global_config: dict[str, Any]) -> None:
        self._face_cooldown = float(global_config.get("face_alert_cooldown_seconds", 5))
        self._last_face_alert: dict[str, float] = {}
        zone_trigger = str(global_config.get("zone_trigger_point", "foot"))
        self.zone_rules = ZoneRules(
            zones=camera_config.get("zones", []),
            presence_regions=camera_config.get("presence_regions", []),
            zone_trigger_point=zone_trigger,
        )
        self.crowd_rules = CrowdRules(
            crowd_roi=camera_config.get("crowd_roi"),
            threshold=global_config.get("crowd_threshold", 5),
            confirm_ticks=global_config.get("crowd_confirm_ticks", 1),
        )
        self.activity_rules = ActivityRules(
            dwell_zones=camera_config.get("dwell_zones", []),
            line_cross=camera_config.get("line_cross", []),
            dwell_alert_seconds=global_config.get("dwell_alert_seconds", 30),
        )

    def evaluate(
        self,
        camera_id: str,
        persons: list[Detection],
        faces: list[Detection],
    ) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        events.extend(self.zone_rules.evaluate(camera_id, persons))
        events.extend(self.crowd_rules.evaluate(camera_id, persons))
        events.extend(self.activity_rules.evaluate(camera_id, persons))
        if faces:
            now = time.time()
            last = self._last_face_alert.get(camera_id, 0.0)
            if now - last >= self._face_cooldown:
                self._last_face_alert[camera_id] = now
                for face in faces:
                    events.append(
                        RuleEvent(
                            type="face_detected",
                            camera_id=camera_id,
                            metadata={
                                "bbox": [face.x1, face.y1, face.x2, face.y2],
                                "confidence": face.confidence,
                            },
                        )
                    )
        return events
