"""Alert normalization and persistence."""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from securevu.alerts.database import Database
from securevu.health.monitor import HealthStatus
from securevu.types import RuleEvent

logger = logging.getLogger(__name__)


class AlertDispatcher:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._pending_clips: dict[str, str] = {}

    def dispatch(
        self,
        event: RuleEvent,
        clip_path: str | None = None,
        event_id: str | None = None,
    ) -> str:
        event_id = self.db.insert_event(
            camera_id=event.camera_id,
            event_type=event.type,
            metadata=event.metadata,
            clip_path=clip_path,
            event_id=event_id,
        )
        pending_clip = self._pending_clips.pop(event_id, None)
        if pending_clip:
            self.db.update_event_clip(event_id, pending_clip)
            logger.info("Attached deferred clip for event %s", event_id)
        logger.info(
            "Alert [%s] camera=%s type=%s",
            event_id,
            event.camera_id,
            event.type,
        )
        return event_id

    def attach_clip(self, event_id: str, clip_path: str) -> None:
        if self.db.update_event_clip(event_id, clip_path):
            logger.info("Attached clip for event %s", event_id)
            return
        self._pending_clips[event_id] = clip_path
        logger.info("Deferred clip attachment for event %s (row not ready)", event_id)

    def record_health(self, camera_id: str, status: HealthStatus | dict[str, Any]) -> None:
        if isinstance(status, dict):
            self.db.upsert_health(camera_id, status)
        else:
            self.db.upsert_health(camera_id, asdict(status))

    def get_events(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self.db.get_events(**kwargs)

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        return self.db.get_event(event_id)
