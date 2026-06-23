"""SQLite persistence for events and camera health."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Database:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                camera_id TEXT NOT NULL,
                type TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                metadata TEXT,
                clip_path TEXT
            );
            CREATE TABLE IF NOT EXISTS camera_health (
                camera_id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                status_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera_id);
            CREATE INDEX IF NOT EXISTS idx_events_type ON events(type);
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
            """
        )
        self.conn.commit()

    def insert_event(
        self,
        camera_id: str,
        event_type: str,
        metadata: dict[str, Any],
        clip_path: str | None = None,
        event_id: str | None = None,
    ) -> str:
        eid = event_id or str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO events (id, camera_id, type, timestamp, metadata, clip_path)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    camera_id=excluded.camera_id,
                    type=excluded.type,
                    metadata=excluded.metadata,
                    clip_path=COALESCE(events.clip_path, excluded.clip_path)
                """,
                (eid, camera_id, event_type, ts, json.dumps(metadata), clip_path),
            )
            self.conn.commit()
        return eid

    def update_event_clip(self, event_id: str, clip_path: str) -> bool:
        with self._lock:
            cur = self.conn.execute(
                "UPDATE events SET clip_path = ? WHERE id = ?",
                (clip_path, event_id),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def get_events(
        self,
        camera_id: str | None = None,
        event_type: str | None = None,
        since: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM events WHERE 1=1"
        params: list[Any] = []
        if camera_id:
            query += " AND camera_id = ?"
            params.append(camera_id)
        if event_type:
            query += " AND type = ?"
            params.append(event_type)
        if since:
            query += " AND timestamp > ?"
            params.append(since)
        query += " ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._lock:
            rows = self.conn.execute(query, params).fetchall()
        return [self._row_to_event(r) for r in rows]

    def backfill_clips(self, clips_dir: Path) -> int:
        """Attach on-disk clip files to events missing clip_path."""
        if not clips_dir.is_dir():
            return 0
        updated = 0
        for clip in clips_dir.glob("*.mp4"):
            stem = clip.stem
            if "_" not in stem:
                continue
            event_id = stem.split("_", 1)[1]
            if self.update_event_clip(event_id, str(clip)):
                updated += 1
        return updated

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return self._row_to_event(row) if row else None

    def upsert_health(self, camera_id: str, status: dict[str, Any]) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO camera_health (camera_id, updated_at, status_json)
                VALUES (?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET updated_at=excluded.updated_at, status_json=excluded.status_json
                """,
                (camera_id, ts, json.dumps(status)),
            )
            self.conn.commit()

    def get_health(self, camera_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM camera_health WHERE camera_id = ?", (camera_id,)
            ).fetchone()
        if not row:
            return None
        return {
            "camera_id": row["camera_id"],
            "updated_at": row["updated_at"],
            "status": json.loads(row["status_json"]),
        }

    def get_all_health(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM camera_health").fetchall()
        return [
            {
                "camera_id": r["camera_id"],
                "updated_at": r["updated_at"],
                "status": json.loads(r["status_json"]),
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "camera_id": row["camera_id"],
            "type": row["type"],
            "timestamp": row["timestamp"],
            "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
            "clip_path": row["clip_path"],
        }

    def close(self) -> None:
        self.conn.close()
