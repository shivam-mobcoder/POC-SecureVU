#!/usr/bin/env python3
"""Tests for alert/clip synchronization."""

from __future__ import annotations

import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from securevu.alerts.database import Database  # noqa: E402
from securevu.alerts.dispatcher import AlertDispatcher  # noqa: E402
from securevu.types import RuleEvent  # noqa: E402


def test_clip_ready_before_insert() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "test.db")
        dispatcher = AlertDispatcher(db)
        event_id = "test-event-clip-order"

        dispatcher.attach_clip(event_id, "/tmp/fake.mp4")
        dispatcher.dispatch(
            RuleEvent(type="zone_intrusion", camera_id="cam03", metadata={"zone": "test"}),
            event_id=event_id,
        )

        event = db.get_event(event_id)
        assert event is not None
        assert event["clip_path"] == "/tmp/fake.mp4"


def test_insert_does_not_clear_clip_path() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "test.db")
        dispatcher = AlertDispatcher(db)
        event_id = "test-event-preserve"

        dispatcher.dispatch(
            RuleEvent(type="zone_intrusion", camera_id="cam03", metadata={"zone": "a"}),
            event_id=event_id,
        )
        dispatcher.attach_clip(event_id, "/tmp/clip.mp4")
        dispatcher.dispatch(
            RuleEvent(type="zone_intrusion", camera_id="cam03", metadata={"zone": "b"}),
            event_id=event_id,
        )

        event = db.get_event(event_id)
        assert event is not None
        assert event["clip_path"] == "/tmp/clip.mp4"
        assert event["metadata"]["zone"] == "b"


def test_concurrent_clip_and_insert() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "test.db")
        dispatcher = AlertDispatcher(db)
        event_id = "test-event-concurrent"

        def attach() -> None:
            dispatcher.attach_clip(event_id, "/tmp/concurrent.mp4")

        def insert() -> None:
            dispatcher.dispatch(
                RuleEvent(type="zone_intrusion", camera_id="cam03", metadata={"zone": "x"}),
                event_id=event_id,
            )

        t1 = threading.Thread(target=attach)
        t2 = threading.Thread(target=insert)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        event = db.get_event(event_id)
        assert event is not None
        assert event["clip_path"] == "/tmp/concurrent.mp4"


def main() -> int:
    test_clip_ready_before_insert()
    test_insert_does_not_clear_clip_path()
    test_concurrent_clip_and_insert()
    print("alert sync tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
